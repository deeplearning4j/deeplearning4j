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

import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.parallel.Isolated;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.factory.Nd4j;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Random;
import java.util.Set;
import java.util.stream.Stream;

import static org.eclipse.deeplearning4j.nd4j.linalg.mixed.DelegationHelperProbe.buildDeclares;
import static org.eclipse.deeplearning4j.nd4j.linalg.mixed.DelegationHelperProbe.helperRan;
import static org.eclipse.deeplearning4j.nd4j.linalg.mixed.DelegationHelperProbe.helperRanOn;
import static org.eclipse.deeplearning4j.nd4j.linalg.mixed.DelegationHelperProbe.withHelpers;
import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assertions.fail;

/**
 * The LINALG region (ADR-0159, graph/kernelspec/LinalgContract.h): lu, cholesky, qr, svd, solve, matrix_inverse and
 * matrix_determinant against double-precision references built from the native op's OWN semantics (partial row
 * pivoting with the first maximum, a 0-based permutation, a lower Cholesky factor read from A's lower triangle with
 * a NaN result for a matrix that is not positive definite, a QR with R_jj >= 0, S descending), square and
 * non-square, single and batched, FLOAT32/DOUBLE plus HALF/BFLOAT16 where the native op declares them, and the
 * singular-matrix results of every op -- all encoded in the result data, never a host status or exception (lu
 * continues LAPACK-style, matrix_inverse is NaN, cholesky's lower triangle is NaN), so CUDA never synchronizes for
 * them. QR and SVD tolerances are derived: the type's unit roundoff times the algorithm's backward-error bound and
 * the conditioning of a test matrix built with known singular values.
 * <p>
 * Delegation parity: the vendor op lists are lu, cholesky and svd (Accelerate's LAPACK rows on an Apple CPU build;
 * the cuSOLVER rows on the CUDA backend). Wherever one of those rows is compiled in for this backend, every case runs
 * once with helpers off (native) and once with helpers on, asserts through op timing
 * ({@link DelegationHelperProbe#helperRanOn}) that the vendor's OWN engine executed (another engine's helper never
 * counts), and compares the two. qr, solve, matrix_inverse, matrix_determinant and log_matrix_determinant have no
 * vendor row (each is several vendor calls, or a vendor call followed by a native step), so with helpers on they run
 * natively: the vendor's engine never records them and the result equals the helpers-off result bit for bit. oneDNN
 * has no linalg primitives, so on a Linux CPU build the native path is the only implementation and is checked
 * against the references.
 */
@Isolated("Toggles the process-wide helper switch and op timing")
public class LinalgRegionParityTest {

    private static final long SEED = 20261030L;

    // ------------------------------------------------------------------------------------------------------------
    // Execution

    private static INDArray[] exec(String op, INDArray[] inputs, boolean[] bArgs, long[] iArgs) {
        INDArray[] copies = new INDArray[inputs.length];
        for (int i = 0; i < inputs.length; i++)
            copies[i] = inputs[i].dup();
        DynamicCustomOp.DynamicCustomOpsBuilder builder = DynamicCustomOp.builder(op).addInputs(copies);
        if (bArgs != null) builder.addBooleanArguments(bArgs);
        if (iArgs != null) builder.addIntegerArguments(iArgs);
        INDArray[] out = Nd4j.exec(builder.build());
        Nd4j.getExecutioner().commit();
        INDArray[] results = new INDArray[out.length];
        for (int i = 0; i < out.length; i++)
            results[i] = out[i].dup();
        return results;
    }

    private static INDArray[] execWith(boolean helpers, String op, INDArray[] inputs, boolean[] bArgs, long[] iArgs) {
        return withHelpers(helpers, () -> exec(op, inputs, bArgs, iArgs));
    }

    /** accelerate.linalg rows (platform/accelerate/linalg.cpp): FLOAT32 / DOUBLE. */
    private static final Set<String> ACCELERATE_OPS = Set.of("lu", "cholesky", "svd");
    /**
     * cusolver.linalg rows (platform/cusolver/cusolverOps.cu, ENGINE_CUDA): HALF / BFLOAT16 / FLOAT32 / DOUBLE, svd
     * FLOAT32 / DOUBLE only. Not compiled into ZLUDA builds.
     */
    private static final Set<String> CUSOLVER_OPS = Set.of("lu", "cholesky", "svd");
    /**
     * The LINALG ops no vendor lists: qr (geqrf + orgqr, then a native sign normalization), solve (getrf + getrs),
     * matrix_inverse, matrix_determinant and log_matrix_determinant. They run natively on every backend.
     */
    private static final Set<String> NO_ROW_OPS =
            Set.of("qr", "solve", "matrix_inverse", "matrix_determinant", "log_matrix_determinant");
    /** The CUDA backend's class; ZLUDA (JZludaBackend) reports a CUDA executioner but has no cuSOLVER. */
    private static final String CUDA_BACKEND = "JCublasBackend";

    /**
     * The engine ({@link HelperEngineTiming} constant) whose LINALG vendor primitive serves {@code op} at
     * {@code type} on this backend, or null when none is compiled in. A helper on any OTHER engine never counts as
     * the vendor having run.
     */
    private static String vendorEngine(String op, DataType type) {
        boolean floating = type == DataType.FLOAT || type == DataType.DOUBLE;
        if (Nd4j.getEnvironment().isCPU())
            return buildDeclares("HAVE_ACCELERATE") && floating && ACCELERATE_OPS.contains(op)
                    ? HelperEngineTiming.ACCELERATE : null;
        if (!CUDA_BACKEND.equals(Nd4j.getBackend().getClass().getSimpleName()) || !CUSOLVER_OPS.contains(op))
            return null;
        boolean halfWidth = type == DataType.HALF || type == DataType.BFLOAT16;
        if ("svd".equals(op)) return floating ? HelperEngineTiming.CUDA : null;
        return floating || halfWidth ? HelperEngineTiming.CUDA : null;
    }

    /**
     * Native (helpers off) results; when a vendor primitive exists for {@code op} at `type`, also runs helpers on,
     * asserts the vendor's own engine ran exactly when `admitted`, and returns both for the caller's parity comparison.
     * An op in {@link #NO_ROW_OPS} has no vendor primitive: the helpers-on run asserts the vendor's engine never
     * recorded it and, when `admitted` (native writes every element), that its result equals the native one bit for
     * bit.
     */
    private static INDArray[][] nativeAndVendor(DataType type, boolean admitted, String op, INDArray[] inputs,
                                                boolean[] bArgs, long[] iArgs) {
        INDArray[] nativeOut = execWith(false, op, inputs, bArgs, iArgs);
        String engine = vendorEngine(op, type);
        if (engine == null) {
            if (NO_ROW_OPS.contains(op)) assertRunsNatively(type, admitted, op, nativeOut, inputs, bArgs, iArgs);
            return new INDArray[][]{nativeOut, null};
        }
        INDArray[][] vendorOut = new INDArray[1][];
        boolean ran = helperRanOn(op, engine, () -> vendorOut[0] = execWith(true, op, inputs, bArgs, iArgs));
        assertEquals(admitted, ran, op + " " + engine + " vendor admission for " + type + " "
                + Arrays.toString(inputs[0].shape()));
        return new INDArray[][]{nativeOut, vendorOut[0]};
    }

    /**
     * Runs an op no vendor lists with helpers on. Accelerate's engine on a CPU backend and the CUDA engine (cuSOLVER)
     * on a CUDA backend are the ones that used to serve these ops; neither may record the call, and the result is
     * the helpers-off result element for element.
     */
    private static void assertRunsNatively(DataType type, boolean compareValues, String op, INDArray[] nativeOut,
                                           INDArray[] inputs, boolean[] bArgs, long[] iArgs) {
        String vendor = Nd4j.getEnvironment().isCPU() ? HelperEngineTiming.ACCELERATE : HelperEngineTiming.CUDA;
        INDArray[][] helperOut = new INDArray[1][];
        HelperEngineTiming.Row row =
                HelperEngineTiming.observe(op, () -> helperOut[0] = execWith(true, op, inputs, bArgs, iArgs));
        String what = op + " " + type + " " + Arrays.toString(inputs[0].shape());
        assertFalse(row.ranOn(vendor), what + ": the " + vendor + " engine ran an op it has no row for");
        assertEquals(nativeOut.length, helperOut[0].length, what + ": output count with helpers on");
        boolean mlirRan = row.ranOn(HelperEngineTiming.MLIR);
        for (int i = 0; i < nativeOut.length; i++) {
            assertEquals(nativeOut[i].dataType(), helperOut[0][i].dataType(), what + ": output " + i + " dtype");
            assertArrayEquals(nativeOut[i].shape(), helperOut[0][i].shape(), what + ": output " + i + " shape");
            if (compareValues) {
                if (mlirRan) {
                    assertAllClose(values(nativeOut[i]), values(helperOut[0][i]), tolerance(type),
                            what + ": output " + i + " with MLIR eager helper matches the native result");
                } else {
                    assertArrayEquals(values(nativeOut[i]), values(helperOut[0][i]),
                            what + ": output " + i + " with helpers on equals the native result");
                }
            }
        }
    }

    // ------------------------------------------------------------------------------------------------------------
    // Values

    private static double[] values(INDArray array) {
        return array.castTo(DataType.DOUBLE).dup('c').data().asDouble();
    }

    private static long[] longs(INDArray array) {
        return array.castTo(DataType.LONG).dup('c').data().asLong();
    }

    private static double tolerance(DataType type) {
        switch (type) {
            case DOUBLE: return 1e-9;
            case FLOAT: return 2e-4;
            case HALF: return 3e-2;
            case BFLOAT16: return 8e-2;
            default: throw new IllegalArgumentException(type.toString());
        }
    }

    private static void assertClose(double expected, double actual, double tol, String message) {
        if (Double.isNaN(expected) && Double.isNaN(actual)) return;
        assertTrue(Math.abs(expected - actual) <= tol * (1 + Math.abs(expected)),
                message + ": expected " + expected + " but was " + actual);
    }

    private static void assertAllClose(double[] expected, double[] actual, double tol, String message) {
        assertEquals(expected.length, actual.length, message + ": length");
        for (int i = 0; i < expected.length; i++)
            assertClose(expected[i], actual[i], tol, message + " [" + i + "]");
    }

    private static long product(long[] shape, int from, int to) {
        long p = 1;
        for (int i = from; i < to; i++)
            p *= shape[i];
        return p;
    }

    /** Random entries in [-1, 1) (no diagonal boost, so partial pivoting exchanges rows), rounded through `type`. */
    private static INDArray general(DataType type, long[] shape, Random rng) {
        double[] v = new double[(int) product(shape, 0, shape.length)];
        for (int i = 0; i < v.length; i++)
            v[i] = 2 * rng.nextDouble() - 1;
        return Nd4j.createFromArray(v).reshape('c', shape).castTo(type);
    }

    /** A batch of well-conditioned square matrices: random entries plus n on the diagonal, rounded through `type`. */
    private static INDArray wellConditioned(DataType type, long[] shape, Random rng) {
        int n = (int) shape[shape.length - 1];
        double[] v = new double[(int) product(shape, 0, shape.length)];
        for (int i = 0; i < v.length; i++) {
            int within = i % (n * n);
            v[i] = 2 * rng.nextDouble() - 1 + (within / n == within % n ? n : 0);
        }
        return Nd4j.createFromArray(v).reshape('c', shape).castTo(type);
    }

    /** A batch of symmetric positive definite matrices B B^T + n I, rounded through `type`. */
    private static INDArray spd(DataType type, long[] shape, Random rng) {
        int n = (int) shape[shape.length - 1];
        int batch = (int) product(shape, 0, shape.length - 2);
        double[] v = new double[batch * n * n];
        for (int b = 0; b < batch; b++) {
            double[] bm = new double[n * n];
            for (int i = 0; i < bm.length; i++)
                bm[i] = rng.nextDouble() - 0.5;
            for (int i = 0; i < n; i++)
                for (int j = 0; j < n; j++) {
                    double s = i == j ? n : 0;
                    for (int k = 0; k < n; k++)
                        s += bm[i * n + k] * bm[j * n + k];
                    v[b * n * n + i * n + j] = s;
                }
        }
        return Nd4j.createFromArray(v).reshape('c', shape).castTo(type);
    }

    private static double[] matmul(double[] a, int m, int k, double[] b, int n) {
        double[] c = new double[m * n];
        for (int i = 0; i < m; i++)
            for (int j = 0; j < n; j++) {
                double s = 0;
                for (int p = 0; p < k; p++)
                    s += a[i * k + p] * b[p * n + j];
                c[i * n + j] = s;
            }
        return c;
    }

    private static double[] transpose(double[] a, int rows, int cols) {
        double[] t = new double[rows * cols];
        for (int i = 0; i < rows; i++)
            for (int j = 0; j < cols; j++)
                t[j * rows + i] = a[i * cols + j];
        return t;
    }

    private static double[] slice(double[] all, int index, int length) {
        return Arrays.copyOfRange(all, index * length, (index + 1) * length);
    }

    private static double[] identity(int n) {
        double[] id = new double[n * n];
        for (int i = 0; i < n; i++)
            id[i * n + i] = 1;
        return id;
    }

    // ------------------------------------------------------------------------------------------------------------
    // Derived error bounds (QR, SVD): every tolerance is the type's unit roundoff times a bound from the rounding
    // analysis of the algorithm and the conditioning of the test matrix -- no tuned factors.

    /** The 2-norm condition number the QR/SVD test matrices are built with (a property of the input, not a tolerance). */
    private static final double CONDITION = 100;

    /** u = 2^-p, p the significand bits of the format (IEEE binary64 / binary32 / binary16, bfloat16). */
    private static double unitRoundoff(DataType type) {
        switch (type) {
            case DOUBLE: return Math.ulp(1.0) / 2;
            case FLOAT: return Math.ulp(1.0f) / 2;
            case HALF: return Math.scalb(1.0, -11);
            case BFLOAT16: return Math.scalb(1.0, -8);
            default: throw new IllegalArgumentException(type.toString());
        }
    }

    /** Higham's gamma_k = k u / (1 - k u): the relative error bound of k accumulated roundings. */
    private static double gamma(double k, double u) {
        double ku = k * u;
        assertTrue(ku < 1, "gamma_" + k + " is undefined at u = " + u);
        return ku / (1 - ku);
    }

    private static double frobenius(double[] a) {
        double s = 0;
        for (double v : a)
            s += v * v;
        return Math.sqrt(s);
    }

    private static double[] difference(double[] a, double[] b) {
        assertEquals(a.length, b.length, "operand lengths");
        double[] d = new double[a.length];
        for (int i = 0; i < a.length; i++)
            d[i] = a[i] - b[i];
        return d;
    }

    private static void assertWithin(double actual, double bound, String message) {
        assertTrue(actual <= bound, message + ": " + actual + " exceeds the bound " + bound);
    }

    /** A random orthogonal n x n matrix: the product of n Householder reflections of Gaussian vectors. */
    private static double[] randomOrthogonal(int n, Random rng) {
        double[] q = identity(n);
        for (int r = 0; r < n; r++) {
            double[] v = new double[n];
            double vv = 0;
            for (int i = 0; i < n; i++) {
                v[i] = rng.nextGaussian();
                vv += v[i] * v[i];
            }
            // q <- q (I - 2 v v^T / v^T v)
            for (int i = 0; i < n; i++) {
                double qv = 0;
                for (int j = 0; j < n; j++)
                    qv += q[i * n + j] * v[j];
                for (int j = 0; j < n; j++)
                    q[i * n + j] -= 2 * qv * v[j] / vv;
            }
        }
        return q;
    }

    /** k singular values from 1 down to 1 / CONDITION, geometrically spaced (well separated: known gaps). */
    private static double[] geometricSingularValues(int k) {
        double[] sigma = new double[k];
        for (int i = 0; i < k; i++)
            sigma[i] = k == 1 ? 1 : Math.pow(CONDITION, -(double) i / (k - 1));
        return sigma;
    }

    /** A batch of m x n matrices U diag(sigma) V^T with U, V random orthogonal, rounded through `type`. */
    private static INDArray withSingularValues(DataType type, long[] shape, double[] sigma, Random rng) {
        int m = (int) shape[shape.length - 2], n = (int) shape[shape.length - 1], k = Math.min(m, n);
        int batch = (int) product(shape, 0, shape.length - 2);
        double[] v = new double[batch * m * n];
        for (int b = 0; b < batch; b++) {
            double[] left = randomOrthogonal(m, rng), right = randomOrthogonal(n, rng);
            for (int i = 0; i < m; i++)
                for (int j = 0; j < n; j++) {
                    double s = 0;
                    for (int p = 0; p < k; p++)
                        s += left[i * m + p] * sigma[p] * right[j * n + p];
                    v[b * m * n + i * n + j] = s;
                }
        }
        return Nd4j.createFromArray(v).reshape('c', shape).castTo(type);
    }

    /**
     * ||A - Q R||_F / ||A||_F for Householder or modified Gram-Schmidt QR: gamma_{mn} (Higham, Accuracy and Stability
     * of Numerical Algorithms, 2nd ed., Thm 19.4; MGS has the same backward error, Thm 19.13), plus the rounding of
     * both stored factors into the output type (gamma_2 per product term; || |Q| |R| ||_F <= sqrt(k) ||A||_F).
     */
    private static double qrBackwardBound(int m, int n, double u) {
        return gamma(m * n, u) + gamma(2, u) * Math.sqrt(Math.min(m, n));
    }

    /**
     * ||I - Q^T Q||_F: MGS loses orthogonality in proportion to kappa_2(A) (Higham Thm 19.13, Bjorck 1967), Householder
     * does not, so the bound sqrt(k) gamma_{mn} kappa covers both, plus Q's own storage rounding (gamma_2 per entry of
     * the k x k product).
     */
    private static double qrOrthogonalityBound(int m, int n, double u, double condition) {
        int k = Math.min(m, n);
        return Math.sqrt(k) * gamma(m * n, u) * condition + gamma(2, u) * k;
    }

    /**
     * The relative off-diagonal threshold at which this backend's SVD stops: helpers/impl/jacobiSVD.cpp stops at
     * 2 * DataTypeUtils::eps<T>() (eps = 2u), and helpers/cuda/svd.cu sets gesvdj's tolerance to the machine epsilon of
     * the work type (solverTolerance: 2u of FLOAT32 for every 32-bit-or-narrower storage, 2u of FLOAT64 for DOUBLE).
     * A parameter of the solver, not a tuned factor: the backward error of a Jacobi SVD is bounded by the off-diagonal
     * mass it stops at.
     */
    private static double svdStoppingTolerance(DataType type) {
        if (Nd4j.getEnvironment().isCPU()) return 2 * (2 * unitRoundoff(type));
        return 2 * unitRoundoff(type == DataType.DOUBLE ? DataType.DOUBLE : DataType.FLOAT);
    }

    /**
     * ||A - U S V^T||_F / ||A||_F for an SVD built from orthogonal transformations: gamma_{mn} for the transformations,
     * the off-diagonal mass a Jacobi solver leaves when it stops at relative threshold tau (at most max(m, n)^2
     * entries of size tau ||A||, Frobenius <= max(m, n) tau ||A||), and gamma_3 for storing U, S and V.
     */
    private static double svdBackwardBound(int m, int n, DataType type) {
        double u = unitRoundoff(type);
        return gamma(m * n, u) + Math.max(m, n) * svdStoppingTolerance(type) + gamma(3, u);
    }

    /** The gap of singular value i to the rest of the spectrum seen by a `rows`-row singular vector (Wedin). */
    private static double singularGap(double[] sigma, int i, int rows) {
        double gap = Double.POSITIVE_INFINITY;
        for (int j = 0; j < sigma.length; j++)
            if (j != i) gap = Math.min(gap, Math.abs(sigma[i] - sigma[j]));
        // a vector with more rows than singular values also sees the zero singular values of the complement
        if (rows > sigma.length) gap = Math.min(gap, sigma[i]);
        return gap;
    }

    // ------------------------------------------------------------------------------------------------------------
    // References from the native op's own algorithms

    /**
     * helpers/cpu/lup.cpp luNN_: partial pivoting with the FIRST maximum magnitude over rows i..n-1, for i < n - 1,
     * the permutation built by swapping a 0..n-1 sequence. Returns the packed L\U factors; fills `perm`.
     */
    private static double[] luReference(double[] a, int n, long[] perm) {
        double[] m = a.clone();
        for (int i = 0; i < n; i++)
            perm[i] = i;
        for (int i = 0; i < n - 1; i++) {
            int p = -1;
            double best = 0;
            for (int r = i; r < n; r++)
                if (Math.abs(m[r * n + i]) > best) {
                    best = Math.abs(m[r * n + i]);
                    p = r;
                }
            if (p < 0) throw new IllegalStateException("singular");
            for (int c = 0; c < n; c++) {
                double t = m[i * n + c];
                m[i * n + c] = m[p * n + c];
                m[p * n + c] = t;
            }
            long t = perm[i];
            perm[i] = perm[p];
            perm[p] = t;
            for (int j = i + 1; j < n; j++) {
                m[j * n + i] /= m[i * n + i];
                for (int k = i + 1; k < n; k++)
                    m[j * n + k] -= m[j * n + i] * m[i * n + k];
            }
        }
        return m;
    }

    /** P A rebuilt from packed L\U (unit lower) factors: L U. */
    private static double[] luProduct(double[] lu, int n) {
        double[] l = new double[n * n], u = new double[n * n];
        for (int i = 0; i < n; i++)
            for (int j = 0; j < n; j++) {
                if (j < i) l[i * n + j] = lu[i * n + j];
                else u[i * n + j] = lu[i * n + j];
                if (i == j) l[i * n + j] = 1;
            }
        return matmul(l, n, n, u, n);
    }

    private static double determinantReference(double[] a, int n) {
        long[] perm = new long[n];
        double[] lu;
        try {
            lu = luReference(a, n, perm);
        } catch (IllegalStateException singular) {
            return 0;
        }
        double det = 1;
        for (int i = 0; i < n; i++)
            det *= lu[i * n + i];
        // the permutation's parity
        long[] p = perm.clone();
        boolean odd = false;
        for (int i = 0; i < n; i++)
            while (p[i] != i) {
                int j = (int) p[i];
                long t = p[i];
                p[i] = p[j];
                p[j] = t;
                odd = !odd;
            }
        return odd ? -det : det;
    }

    // ------------------------------------------------------------------------------------------------------------
    // lu

    static Stream<Arguments> luCases() {
        List<Arguments> out = new ArrayList<>();
        for (DataType type : new DataType[]{DataType.DOUBLE, DataType.FLOAT, DataType.HALF, DataType.BFLOAT16})
            for (long[] shape : new long[][]{{4, 4}, {2, 3, 5, 5}})
                out.add(Arguments.of(type, shape));
        return out.stream();
    }

    @ParameterizedTest(name = "lu {0} {1}")
    @MethodSource("luCases")
    public void luMatchesNativeSemantics(DataType type, long[] shape) {
        Random rng = new Random(SEED);
        INDArray a = general(type, shape, rng);
        INDArray[][] runs = nativeAndVendor(type, true, "lu", new INDArray[]{a}, null, null);
        int n = (int) shape[shape.length - 1];
        int batch = (int) product(shape, 0, shape.length - 2);
        double tol = tolerance(type);
        double[] in = values(a);
        boolean exactPivots = type == DataType.DOUBLE || type == DataType.FLOAT;
        for (INDArray[] out : runs) {
            if (out == null) continue;
            assertEquals(DataType.INT, out[1].dataType(), "lu's default permutation type");
            double[] lu = values(out[0]);
            long[] perm = longs(out[1]);
            for (int b = 0; b < batch; b++) {
                double[] matrix = slice(in, b, n * n);
                long[] p = Arrays.copyOfRange(perm, b * n, (b + 1) * n);
                long[] sorted = p.clone();
                Arrays.sort(sorted);
                for (int i = 0; i < n; i++)
                    assertEquals(i, sorted[i], "the permutation output is a 0-based permutation");
                // P A == L U, with row i of P A being row p[i] of A
                double[] pa = new double[n * n];
                for (int i = 0; i < n; i++)
                    System.arraycopy(matrix, (int) p[i] * n, pa, i * n, n);
                assertAllClose(pa, luProduct(slice(lu, b, n * n), n), 4 * tol * n, "P A == L U, matrix " + b);
                if (exactPivots) {
                    long[] refPerm = new long[n];
                    double[] ref = luReference(matrix, n, refPerm);
                    assertArrayEquals(refPerm, p, "native's pivot sequence, matrix " + b);
                    assertAllClose(ref, slice(lu, b, n * n), tol * n, "native's packed factors, matrix " + b);
                }
            }
        }
        if (runs[1] != null) {
            assertArrayEquals(longs(runs[0][1]), longs(runs[1][1]), "vendor permutation == native permutation");
            assertAllClose(values(runs[0][0]), values(runs[1][0]), tol * n, "vendor factors == native factors");
        }
    }

    /**
     * LINALG SINGULAR_CONTINUES (LinalgContract.h; ADR-0159 §3p behaviour change -- lu used to throw): a pivot column
     * that is exactly zero at and below the diagonal gets no row exchange and no scaling, so U_kk = 0 and L's column
     * stays exactly 0, and the factorization goes on -- LAPACK getrf's rule, the same on CPU, CUDA (cuSOLVER) and
     * Accelerate, with nothing thrown and no host status (CUDA keeps the info word on the device).
     */
    @Test
    public void luZeroPivotColumnContinuesLapackStyle() {
        for (DataType type : new DataType[]{DataType.DOUBLE, DataType.FLOAT}) {
            // column 0 is zero: no exchange at step 0; step 1 pivots row 2 (|3| > |2|): P A = [[0,1,2],[0,3,4],[0,2,1]]
            INDArray zeroColumn = Nd4j.createFromArray(new double[][]{{0, 1, 2}, {0, 2, 1}, {0, 3, 4}}).castTo(type);
            INDArray[][] runs = nativeAndVendor(type, true, "lu", new INDArray[]{zeroColumn}, null, null);
            double u = unitRoundoff(type);
            for (INDArray[] out : runs) {
                if (out == null) continue;
                assertArrayEquals(new long[]{0, 2, 1}, longs(out[1]), "the zero column exchanges nothing");
                double[] lu = values(out[0]);
                assertEquals(0.0, lu[0], 0.0, "U_00 is the exact zero pivot");
                assertEquals(0.0, lu[3], 0.0, "L_10 is an unscaled exact zero");
                assertEquals(0.0, lu[6], 0.0, "L_20 is an unscaled exact zero");
                // rows 0 and 1 of U are rows of A, untouched by any elimination: exact
                assertArrayEquals(new double[]{1, 2, 3, 4}, new double[]{lu[1], lu[2], lu[4], lu[5]}, 0.0,
                        "U's first two rows are copied rows of A");
                // L_21 = 2 / 3: a division, or getrf's reciprocal and multiply (gamma_2); U_22 = 1 - L_21 * 4: L_21's
                // error, the product and the difference (gamma_4 of its terms' magnitudes)
                assertWithin(Math.abs(lu[7] - 2.0 / 3), gamma(2, u) * (2.0 / 3), "L_21");
                assertWithin(Math.abs(lu[8] + 5.0 / 3), gamma(4, u) * (1 + (2.0 / 3) * 4), "U_22");
            }

            // only the LAST pivot is zero: native finishes with U_nn = 0
            INDArray lastPivot = Nd4j.createFromArray(new double[][]{{1, 2}, {2, 4}}).castTo(type);
            INDArray[][] lastRuns = nativeAndVendor(type, true, "lu", new INDArray[]{lastPivot}, null, null);
            for (INDArray[] out : lastRuns) {
                if (out == null) continue;
                assertArrayEquals(new long[]{1, 0}, longs(out[1]));
                // every step is exact in binary floating point (1/2, 2 - 0.5 * 4)
                assertArrayEquals(new double[]{2, 4, 0.5, 0}, values(out[0]), 0.0, "factors of [[1,2],[2,4]]");
            }
        }
    }

    /** Stacks `matrices` (each n x n) into one [count, n, n] batch of `type`. */
    private static INDArray batchOf(DataType type, double[][]... matrices) {
        int n = matrices[0].length;
        double[] flat = new double[matrices.length * n * n];
        for (int b = 0; b < matrices.length; b++)
            for (int i = 0; i < n; i++)
                System.arraycopy(matrices[b][i], 0, flat, (b * n + i) * n, n);
        return Nd4j.createFromArray(flat).reshape('c', matrices.length, n, n).castTo(type);
    }

    private static double[][] randomMatrix(int n, Random rng) {
        double[][] a = new double[n][n];
        for (int i = 0; i < n; i++)
            for (int j = 0; j < n; j++)
                a[i][j] = 2 * rng.nextDouble() - 1 + (i == j ? n : 0);
        return a;
    }

    /**
     * A singular matrix in a batch is handled on its own: its result is the contract's (lu: SINGULAR_CONTINUES,
     * matrix_inverse: all NaN) and every neighbour is bit-identical to factorizing / inverting it alone.
     */
    @Test
    public void singularMatrixInABatchLeavesItsNeighboursBitExact() {
        Random rng = new Random(SEED);
        double[][] zeroColumn = {{0, 1, 2}, {0, 2, 1}, {0, 3, 4}};
        // rank 2: its LU's last pivot is an exact zero (every step exact in binary floating point)
        double[][] singular = {{1, 2, 3}, {2, 4, 6}, {1, 0, 1}};
        for (DataType type : new DataType[]{DataType.DOUBLE, DataType.FLOAT}) {
            double[][] left = randomMatrix(3, rng), right = randomMatrix(3, rng);
            // lu and matrix_inverse share every backend's row set, so lu's engine speaks for both
            for (boolean helpers : vendorEngine("lu", type) != null ? new boolean[]{false, true} : new boolean[]{false}) {
                String run = type + ", helpers " + helpers;

                INDArray[] lu = execWith(helpers, "lu", new INDArray[]{batchOf(type, left, zeroColumn, right)}, null, null);
                double[] factors = values(lu[0]);
                long[] perm = longs(lu[1]);
                double[][][] alone = {left, zeroColumn, right};
                for (int b = 0; b < 3; b++) {
                    INDArray[] single = execWith(helpers, "lu", new INDArray[]{batchOf(type, alone[b])}, null, null);
                    assertArrayEquals(values(single[0]), slice(factors, b, 9), "lu factors of matrix " + b + " == alone, " + run);
                    assertArrayEquals(longs(single[1]), Arrays.copyOfRange(perm, b * 3, b * 3 + 3),
                            "lu permutation of matrix " + b + " == alone, " + run);
                }
                assertEquals(0.0, factors[9], 0.0, "the zero-column matrix's U_00 is an exact zero, " + run);

                INDArray[] inverse = execWith(helpers, "matrix_inverse",
                        new INDArray[]{batchOf(type, left, singular, right)}, null, null);
                double[] inv = values(inverse[0]);
                for (double v : slice(inv, 1, 9))
                    assertTrue(Double.isNaN(v), "the singular matrix's inverse is all NaN, " + run);
                double[][][] neighbours = {left, null, right};
                for (int b : new int[]{0, 2}) {
                    double[] expected = values(execWith(helpers, "matrix_inverse",
                            new INDArray[]{batchOf(type, neighbours[b])}, null, null)[0]);
                    assertArrayEquals(expected, slice(inv, b, 9), "inverse of matrix " + b + " == alone, " + run);
                    for (double v : expected)
                        assertFalse(Double.isNaN(v), "a regular neighbour has a finite inverse, " + run);
                }
            }
        }
    }

    // ------------------------------------------------------------------------------------------------------------
    // cholesky

    static Stream<Arguments> choleskyCases() {
        List<Arguments> out = new ArrayList<>();
        for (DataType type : new DataType[]{DataType.DOUBLE, DataType.FLOAT, DataType.HALF, DataType.BFLOAT16}) {
            for (long[] shape : new long[][]{{5, 5}, {2, 3, 4, 4}})
                out.add(Arguments.of(type, shape));
            // n >= 32: cuSOLVER's potrfBatched runs unpadded (n < 32 pads to lda 32)
            if (type == DataType.DOUBLE || type == DataType.FLOAT) out.add(Arguments.of(type, new long[]{40, 40}));
        }
        return out.stream();
    }

    @ParameterizedTest(name = "cholesky {0} {1}")
    @MethodSource("choleskyCases")
    public void choleskyMatchesNativeSemantics(DataType type, long[] shape) {
        Random rng = new Random(SEED);
        INDArray a = spd(type, shape, rng);
        INDArray[][] runs = nativeAndVendor(type, true, "cholesky", new INDArray[]{a}, null, null);
        int n = (int) shape[shape.length - 1];
        int batch = (int) product(shape, 0, shape.length - 2);
        double tol = tolerance(type);
        double[] in = values(a);
        for (INDArray[] out : runs) {
            if (out == null) continue;
            double[] l = values(out[0]);
            for (int b = 0; b < batch; b++) {
                double[] lb = slice(l, b, n * n);
                for (int i = 0; i < n; i++)
                    for (int j = i + 1; j < n; j++)
                        assertEquals(0.0, lb[i * n + j], "strict upper triangle is zero");
                double[] llt = matmul(lb, n, n, transpose(lb, n, n), n);
                assertAllClose(slice(in, b, n * n), llt, 4 * tol * n, "L L^T == A, matrix " + b);
            }
        }
        if (runs[1] != null) assertAllClose(values(runs[0][0]), values(runs[1][0]), tol * n, "vendor L == native L");
    }

    @Test
    public void choleskyReadsOnlyTheLowerTriangle() {
        Random rng = new Random(SEED);
        for (DataType type : new DataType[]{DataType.DOUBLE, DataType.FLOAT}) {
            INDArray symmetric = spd(type, new long[]{4, 4}, rng);
            INDArray garbageUpper = symmetric.dup();
            for (int i = 0; i < 4; i++)
                for (int j = i + 1; j < 4; j++)
                    garbageUpper.putScalar(new long[]{i, j}, 1000 + i + j);
            for (boolean helpers : new boolean[]{false, true}) {
                INDArray expected = execWith(helpers, "cholesky", new INDArray[]{symmetric}, null, null)[0];
                INDArray actual = execWith(helpers, "cholesky", new INDArray[]{garbageUpper}, null, null)[0];
                assertArrayEquals(values(expected), values(actual), 0.0,
                        "cholesky reads only A's lower triangle, helpers " + helpers);
            }
        }
    }

    @Test
    public void choleskyNotPositiveDefiniteIsNaNLowerZeroUpper() {
        Random rng = new Random(SEED);
        for (DataType type : new DataType[]{DataType.DOUBLE, DataType.FLOAT}) {
            // batch: [PD, not PD, PD]
            INDArray batch = spd(type, new long[]{3, 3, 3}, rng);
            INDArray notPd = Nd4j.createFromArray(new double[][]{{1, 2, 0}, {2, 1, 0}, {0, 0, 1}}).castTo(type);
            batch.tensorAlongDimension(1, 1, 2).assign(notPd);
            INDArray pdOnly = batch.dup();
            INDArray[][] runs = nativeAndVendor(type, true, "cholesky", new INDArray[]{batch}, null, null);
            for (INDArray[] out : runs) {
                if (out == null) continue;
                double[] l = values(out[0]);
                double[] bad = slice(l, 1, 9);
                for (int i = 0; i < 3; i++)
                    for (int j = 0; j < 3; j++) {
                        if (j <= i) assertTrue(Double.isNaN(bad[i * 3 + j]), "not PD: lower triangle is NaN");
                        else assertEquals(0.0, bad[i * 3 + j], "not PD: strict upper triangle is zero");
                    }
                double[] in = values(pdOnly);
                for (int b : new int[]{0, 2}) {
                    double[] lb = slice(l, b, 9);
                    for (double v : lb)
                        assertFalse(Double.isNaN(v), "a positive definite neighbor is untouched");
                    assertAllClose(slice(in, b, 9), matmul(lb, 3, 3, transpose(lb, 3, 3), 3), 4 * tolerance(type) * 3,
                            "L L^T == A for the positive definite matrix " + b);
                }
            }
        }
    }

    // ------------------------------------------------------------------------------------------------------------
    // qr

    static Stream<Arguments> qrCases() {
        List<Arguments> out = new ArrayList<>();
        for (DataType type : new DataType[]{DataType.DOUBLE, DataType.FLOAT}) {
            out.add(Arguments.of(type, new long[]{5, 3}, false, true));
            out.add(Arguments.of(type, new long[]{4, 4}, false, true));
            out.add(Arguments.of(type, new long[]{4, 4}, true, true));
            out.add(Arguments.of(type, new long[]{3, 5}, true, true));
            out.add(Arguments.of(type, new long[]{2, 5, 3}, false, true));
            // the two native shapes with unwritten elements: no value to compare, only that no vendor runs
            out.add(Arguments.of(type, new long[]{3, 5}, false, false));
            out.add(Arguments.of(type, new long[]{5, 3}, true, false));
        }
        return out.stream();
    }

    @ParameterizedTest(name = "qr {0} {1} full={2}")
    @MethodSource("qrCases")
    public void qrMatchesNativeSemantics(DataType type, long[] shape, boolean full, boolean admitted) {
        Random rng = new Random(SEED);
        int m = (int) shape[shape.length - 2], n = (int) shape[shape.length - 1], k = Math.min(m, n);
        // kappa_2(A) = CONDITION and ||A||_2 = 1 by construction, so every bound below is known exactly
        double[] sigma = geometricSingularValues(k);
        INDArray a = withSingularValues(type, shape, sigma, rng);
        INDArray[][] runs = nativeAndVendor(type, admitted, "qr", new INDArray[]{a}, new boolean[]{full}, null);
        if (!admitted) return;  // native's own unwritten elements: no value to compare
        int batch = (int) product(shape, 0, shape.length - 2);
        double u = unitRoundoff(type);
        double backward = qrBackwardBound(m, n, u);
        double orthogonality = qrOrthogonalityBound(m, n, u, CONDITION);
        double[] in = values(a);
        for (INDArray[] out : runs) {
            if (out == null) continue;
            assertEquals(k, out[0].size(-1), "Q is m x min(m, n)");
            assertEquals(k, out[1].size(-2), "R is min(m, n) x n");
            double[] q = values(out[0]), r = values(out[1]);
            for (int b = 0; b < batch; b++) {
                double[] ab = slice(in, b, m * n), qb = slice(q, b, m * k), rb = slice(r, b, k * n);
                for (int i = 0; i < k; i++) {
                    assertTrue(rb[i * n + i] >= 0, "R's diagonal is non-negative");
                    for (int j = 0; j < Math.min(i, n); j++)
                        assertEquals(0.0, rb[i * n + j], "R is upper triangular");
                }
                assertWithin(frobenius(difference(ab, matmul(qb, m, k, rb, n))), backward * frobenius(ab),
                        "||A - Q R||_F, matrix " + b);
                assertWithin(frobenius(difference(identity(k), matmul(transpose(qb, m, k), k, m, qb, k))), orthogonality,
                        "||I - Q^T Q||_F, matrix " + b);
            }
        }
    }

    // ------------------------------------------------------------------------------------------------------------
    // svd

    static Stream<Arguments> svdCases() {
        List<Arguments> out = new ArrayList<>();
        for (DataType type : new DataType[]{DataType.DOUBLE, DataType.FLOAT})
            for (long[] shape : new long[][]{{4, 3}, {3, 5}, {2, 4, 3}})
                for (boolean full : new boolean[]{false, true})
                    out.add(Arguments.of(type, shape, full));
        return out.stream();
    }

    @ParameterizedTest(name = "svd {0} {1} full={2}")
    @MethodSource("svdCases")
    public void svdMatchesNativeSemantics(DataType type, long[] shape, boolean full) {
        Random rng = new Random(SEED);
        int m = (int) shape[shape.length - 2], n = (int) shape[shape.length - 1], k = Math.min(m, n);
        // the exact singular values are known by construction: S is compared against them, not against a run
        double[] sigma = geometricSingularValues(k);
        INDArray a = withSingularValues(type, shape, sigma, rng);
        INDArray[][] runs = nativeAndVendor(type, true, "svd", new INDArray[]{a}, null, new long[]{full ? 1 : 0, 1, 16});
        int uCols = full ? m : k, vCols = full ? n : k;
        int batch = (int) product(shape, 0, shape.length - 2);
        double u = unitRoundoff(type);
        double backward = svdBackwardBound(m, n, type);
        double normA = frobenius(sigma);  // ||A||_F of the unrounded matrix; rounding it to `type` adds u ||A||_F
        // Weyl: |sigma_i(A + E) - sigma_i(A)| <= ||E||_2 <= ||E||_F, E the backward error plus the input's rounding
        double valueBound = (backward + u) * normA;
        double[] in = values(a);
        for (INDArray[] out : runs) {
            if (out == null) continue;
            double[] s = values(out[0]), uv = values(out[1]), v = values(out[2]);
            for (int b = 0; b < batch; b++) {
                double[] sb = slice(s, b, k), ub = slice(uv, b, m * uCols), vb = slice(v, b, n * vCols);
                for (int i = 0; i < k; i++)
                    assertWithin(Math.abs(sb[i] - sigma[i]), valueBound, "|S_" + i + " - sigma_" + i + "|, matrix " + b);
                // A == U[:, :k] diag(S) V[:, :k]^T
                double[] rebuilt = new double[m * n];
                for (int i = 0; i < m; i++)
                    for (int j = 0; j < n; j++) {
                        double sum = 0;
                        for (int p = 0; p < k; p++)
                            sum += ub[i * uCols + p] * sb[p] * vb[j * vCols + p];
                        rebuilt[i * n + j] = sum;
                    }
                double[] ab = slice(in, b, m * n);
                assertWithin(frobenius(difference(ab, rebuilt)), backward * frobenius(ab), "||A - U S V^T||_F, matrix " + b);
                // U and V are products of the same orthogonal transformations the backward bound counts
                assertWithin(frobenius(difference(identity(uCols), matmul(transpose(ub, m, uCols), uCols, m, ub, uCols))),
                        backward * Math.sqrt(uCols), "||I - U^T U||_F, matrix " + b);
                assertWithin(frobenius(difference(identity(vCols), matmul(transpose(vb, n, vCols), vCols, n, vb, vCols))),
                        backward * Math.sqrt(vCols), "||I - V^T V||_F, matrix " + b);
            }
        }
        if (runs[1] != null) {
            // both runs are within valueBound of sigma
            assertWithin(frobenius(difference(values(runs[0][0]), values(runs[1][0]))), 2 * valueBound * Math.sqrt(batch * k),
                    "||vendor S - native S||_F");
            // singular vectors are unique up to sign per column: compare each column after aligning its sign. Wedin:
            // sin(angle) <= ||E||_2 / gap per run, and ||x - y|| <= sqrt(2) sin(angle) for unit vectors x, y of
            // aligned sign, so two runs differ by at most 2 sqrt(2) ||E|| / gap
            for (int which = 1; which <= 2; which++) {
                int rows = which == 1 ? m : n, cols = which == 1 ? uCols : vCols;
                double[] nat = values(runs[0][which]), ven = values(runs[1][which]);
                for (int b = 0; b < batch; b++)
                    for (int c = 0; c < k; c++) {
                        double dot = 0;
                        for (int r = 0; r < rows; r++)
                            dot += nat[b * rows * cols + r * cols + c] * ven[b * rows * cols + r * cols + c];
                        double sign = dot < 0 ? -1 : 1;
                        double[] column = new double[rows];
                        for (int r = 0; r < rows; r++)
                            column[r] = nat[b * rows * cols + r * cols + c] - sign * ven[b * rows * cols + r * cols + c];
                        assertWithin(frobenius(column), 2 * Math.sqrt(2) * valueBound / singularGap(sigma, c, rows),
                                (which == 1 ? "U" : "V") + " column " + c + ", matrix " + b);
                    }
            }
        }
    }

    @Test
    public void svdValuesOnlyMatchFullSvd() {
        Random rng = new Random(SEED);
        for (DataType type : new DataType[]{DataType.DOUBLE, DataType.FLOAT}) {
            double[] sigma = geometricSingularValues(4);
            INDArray a = withSingularValues(type, new long[]{2, 5, 4}, sigma, rng);
            INDArray[][] valuesOnly = nativeAndVendor(type, true, "svd", new INDArray[]{a}, null, new long[]{0, 0, 16});
            INDArray[] withVectors = execWith(false, "svd", new INDArray[]{a}, null, new long[]{0, 1, 16});
            // each run is within (backward + u) ||A||_F of sigma (Weyl), so they differ by at most twice that
            double bound = 2 * (svdBackwardBound(5, 4, type) + unitRoundoff(type)) * frobenius(sigma);
            double[] full = values(withVectors[0]);
            for (INDArray[] out : valuesOnly)
                if (out != null) {
                    double[] only = values(out[0]);
                    for (int i = 0; i < full.length; i++)
                        assertWithin(Math.abs(full[i] - only[i]), bound, "S without U/V == S with them [" + i + "]");
                }
        }
    }

    // ------------------------------------------------------------------------------------------------------------
    // solve

    static Stream<Arguments> solveCases() {
        List<Arguments> out = new ArrayList<>();
        for (DataType type : new DataType[]{DataType.DOUBLE, DataType.FLOAT, DataType.HALF})
            for (boolean adjoint : new boolean[]{false, true}) {
                out.add(Arguments.of(type, new long[]{4, 4}, new long[]{4, 3}, adjoint));
                out.add(Arguments.of(type, new long[]{2, 5, 5}, new long[]{2, 5, 2}, adjoint));
            }
        return out.stream();
    }

    @ParameterizedTest(name = "solve {0} {1} {2} adjoint={3}")
    @MethodSource("solveCases")
    public void solveMatchesNativeSemantics(DataType type, long[] aShape, long[] bShape, boolean adjoint) {
        Random rng = new Random(SEED);
        INDArray a = general(type, aShape, rng);
        INDArray rhs = general(type, bShape, rng);
        INDArray[][] runs = nativeAndVendor(type, true, "solve", new INDArray[]{a, rhs}, new boolean[]{adjoint}, null);
        int n = (int) aShape[aShape.length - 1], k = (int) bShape[bShape.length - 1];
        int batch = (int) product(aShape, 0, aShape.length - 2);
        double tol = tolerance(type);
        double[] av = values(a), bv = values(rhs);
        for (INDArray[] out : runs) {
            if (out == null) continue;
            double[] x = values(out[0]);
            for (int b = 0; b < batch; b++) {
                double[] m = slice(av, b, n * n);
                if (adjoint) m = transpose(m, n, n);
                // the residual, relative to the solution's scale (random A may be modestly conditioned)
                double scale = 1;
                for (double xv : slice(x, b, n * k))
                    scale = Math.max(scale, Math.abs(xv));
                double[] mx = matmul(m, n, n, slice(x, b, n * k), k);
                double[] expected = slice(bv, b, n * k);
                for (int i = 0; i < expected.length; i++)
                    assertClose(expected[i], mx[i], 8 * tol * n * scale, (adjoint ? "A^T" : "A") + " X == B");
            }
        }
    }

    // ------------------------------------------------------------------------------------------------------------
    // matrix_inverse / matrix_determinant

    static Stream<Arguments> squareCases() {
        List<Arguments> out = new ArrayList<>();
        for (DataType type : new DataType[]{DataType.DOUBLE, DataType.FLOAT, DataType.HALF, DataType.BFLOAT16}) {
            for (long[] shape : new long[][]{{3, 3}, {2, 3, 4, 4}})
                out.add(Arguments.of(type, shape));
            // a 40 x 40 determinant exceeds HALF's range; low precision stays at small n
            if (type == DataType.DOUBLE || type == DataType.FLOAT) out.add(Arguments.of(type, new long[]{40, 40}));
        }
        return out.stream();
    }

    @ParameterizedTest(name = "matrix_inverse {0} {1}")
    @MethodSource("squareCases")
    public void inverseMatchesNativeSemantics(DataType type, long[] shape) {
        Random rng = new Random(SEED);
        INDArray a = wellConditioned(type, shape, rng);
        INDArray[][] runs = nativeAndVendor(type, true, "matrix_inverse", new INDArray[]{a}, null, null);
        int n = (int) shape[shape.length - 1];
        int batch = (int) product(shape, 0, shape.length - 2);
        double tol = tolerance(type);
        double[] in = values(a);
        for (INDArray[] out : runs) {
            if (out == null) continue;
            double[] inv = values(out[0]);
            for (int b = 0; b < batch; b++)
                assertAllClose(identity(n), matmul(slice(in, b, n * n), n, n, slice(inv, b, n * n), n), 8 * tol * n,
                        "A A^-1 == I, matrix " + b);
        }
    }

    /**
     * LINALG SINGULAR_NAN_INVERSE (LinalgContract.h; ADR-0159 §3p behaviour change -- matrix_inverse used to return
     * Status::VALIDATION): a matrix that is singular under linalgFactorsSingular has an all-NaN inverse and the op
     * succeeds, on every backend.
     */
    @Test
    public void inverseOfSingularIsNaN() {
        for (DataType type : new DataType[]{DataType.DOUBLE, DataType.FLOAT}) {
            INDArray singular = Nd4j.createFromArray(new double[][]{{1, 2, 3}, {2, 4, 6}, {1, 0, 1}}).castTo(type);
            INDArray[][] runs = nativeAndVendor(type, true, "matrix_inverse", new INDArray[]{singular}, null, null);
            for (INDArray[] out : runs) {
                if (out == null) continue;
                assertEquals(type, out[0].dataType(), "the inverse keeps the input type");
                for (double v : values(out[0]))
                    assertTrue(Double.isNaN(v), "matrix_inverse of a singular matrix is all NaN");
            }
        }
    }

    @ParameterizedTest(name = "matrix_determinant {0} {1}")
    @MethodSource("squareCases")
    public void determinantMatchesNativeSemantics(DataType type, long[] shape) {
        Random rng = new Random(SEED);
        // a 40 x 40 well-conditioned matrix has a determinant near 40^40: compare the general (no-boost) ones there
        INDArray a = shape[shape.length - 1] > 8 ? general(type, shape, rng) : wellConditioned(type, shape, rng);
        INDArray[][] runs = nativeAndVendor(type, true, "matrix_determinant", new INDArray[]{a}, null, null);
        int n = (int) shape[shape.length - 1];
        int batch = (int) product(shape, 0, shape.length - 2);
        double tol = tolerance(type);
        double[] in = values(a);
        for (INDArray[] out : runs) {
            if (out == null) continue;
            double[] det = values(out[0]);
            assertEquals(batch, det.length, "one determinant per matrix");
            for (int b = 0; b < batch; b++)
                assertClose(determinantReference(slice(in, b, n * n), n), det[b], 4 * tol * n, "det, matrix " + b);
        }
    }

    @Test
    public void determinantOfSingularIsZero() {
        for (DataType type : new DataType[]{DataType.DOUBLE, DataType.FLOAT}) {
            INDArray singular = Nd4j.createFromArray(new double[][]{{1, 2}, {2, 4}}).castTo(type);
            INDArray[][] runs = nativeAndVendor(type, true, "matrix_determinant", new INDArray[]{singular}, null, null);
            for (INDArray[] out : runs)
                if (out != null) assertEquals(0.0, values(out[0])[0], 0.0, "det of a singular matrix");
        }
    }

    @Test
    public void vendorProbeIsMeaningful() {
        // guards the parity tests above against vacuous success: on a build whose vendor is compiled in, at least
        // one op must actually have been routed to it
        String engine = vendorEngine("lu", DataType.DOUBLE);
        if (engine == null) return;
        INDArray a = wellConditioned(DataType.DOUBLE, new long[]{3, 3}, new Random(SEED));
        assertTrue(helperRanOn("lu", engine, () -> execWith(true, "lu", new INDArray[]{a}, null, null)),
                "the " + engine + " vendor never ran");
        // helpers off: no helper on ANY engine may run
        if (helperRan("lu", () -> execWith(false, "lu", new INDArray[]{a}, null, null)))
            fail("helpers off still ran a helper");
        // an op the vendor does not list never reaches the vendor's engine, with helpers on
        assertFalse(helperRanOn("matrix_determinant", engine,
                () -> execWith(true, "matrix_determinant", new INDArray[]{a}, null, null)),
                "the " + engine + " vendor ran matrix_determinant, which has no row");
    }
}
