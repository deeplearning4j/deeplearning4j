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

package org.eclipse.deeplearning4j.nd4j.linalg;

import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.common.tests.tags.NativeTag;
import org.nd4j.common.tests.tags.TagNames;
import org.nd4j.linalg.BaseNd4jTestWithBackends;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.impl.transforms.custom.Svd;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.factory.Nd4jBackend;
import org.nd4j.linalg.indexing.NDArrayIndex;

import java.util.Random;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Verifies a buffer-overrun guard in {@code libnd4j/include/helpers/impl/jacobiSVD.cpp}
 * ({@code JacobiSVD<T>::evalData}, lines 328-392): the two QR-preconditioning branches must write the
 * Householder sequence into {@code _u}/{@code _v} only when {@code _calcU}/{@code _calcV} is true --
 * {@code if (_fullUV && _calcU) ... else if (_calcU) {...}} and the V equivalent -- not whenever
 * {@code _fullUV} is set regardless of {@code _calcU}/{@code _calcV}. When a side is not requested,
 * {@code JacobiSVD}'s constructor (lines 173-186 of the same file) never allocates {@code _u}/{@code _v}
 * for that side at all, so writing into it would overrun into whatever memory follows.
 *
 * <h2>Reachability: the guard cannot change behaviour through any call site in this codebase</h2>
 * This was traced exhaustively, not just for the public {@code svd} op:
 * <ol>
 *   <li>{@code libnd4j/include/ops/declarable/generic/linalg/svd.cpp:41}: {@code if (calcUV == false)
 *       fullUV = false;} -- the op itself zeroes {@code fullUV} whenever {@code calcUV} is false, before
 *       either ever reaches the helper. So {@code fullUV=true} only ever reaches the helper already paired
 *       with {@code calcUV=true}.</li>
 *   <li>{@code libnd4j/include/ops/declarable/helpers/cpu/svd.cpp:44} and {@code :67}, the only two
 *       {@code helpers::SVD<T>} construction sites in the native library, both call
 *       {@code SVD<T>(*x, switchNum, calcUV, calcUV, fullUV)} -- the identical {@code calcUV} value for
 *       both the {@code calcV} and {@code calcU} constructor parameters. {@code SVD<T>::_calcU} and
 *       {@code _calcV} are therefore equal for every reachable input; there is no code path that requests
 *       one side without the other.</li>
 *   <li>{@code libnd4j/include/helpers/cpu/svd.cpp:1035-1039} (the direct, non-divide-and-conquer path) and
 *       {@code :765} (the divide-and-conquer leaf path) are the only two {@code JacobiSVD<T>} construction
 *       sites in the native library. The direct path derives {@code wantU}/{@code wantV} from
 *       {@code _calcU}/{@code _calcV} (optionally swapped by {@code _transp}, which cannot separate two
 *       equal values); the leaf path hardcodes {@code calcU=true} and {@code fullUV=true} and passes
 *       {@code _calcV} through unmodified for V -- but {@code _calcV} at the leaf is the same {@code SVD<T>}
 *       object's field, which by point 2 equals {@code _calcU}, which by point 1 is {@code true} whenever
 *       {@code _fullUV} reached this object as {@code true}. So at every one of the two construction sites,
 *       {@code _calcU} and {@code _calcV} inside {@code JacobiSVD} are themselves equal, and both are
 *       {@code true} whenever {@code _fullUV} is {@code true}.</li>
 * </ol>
 * Consequently {@code _fullUV && _calcU} is provably equal to plain {@code _fullUV} (and likewise for
 * {@code _calcV}) for every input reachable from the {@code svd} op, {@code loftq_init}, or any other
 * caller in the tree. The guard is real (it replaces a latent out-of-bounds write with a correct check)
 * but is currently defensive/dead code from the native library's own call graph -- not a bug a test can
 * currently trigger through any public entry point. This is flagged in the test report rather than
 * silently assumed.
 *
 * <h2>What this test covers instead</h2>
 * Per the above, this test cannot exercise a behaviour-changing difference between the guarded and
 * unguarded code. What it does instead, as the next best thing:
 * <ul>
 *   <li>Drives small matrices through the <em>direct</em> {@code JacobiSVD} path (shape's column count at or
 *       under {@code switchNum}, so {@code SVD<T>::evalData} takes the {@code matrix.sizeAt(1) <= _switchSize}
 *       branch directly) with both a tall ({@code _rows > _cols}) and a wide ({@code _rows < _cols}) shape, so
 *       both of the two guarded branches in {@code JacobiSVD::evalData} actually execute, with
 *       {@code fullUV=true} and {@code fullUV=false} (the guarded {@code if} and its {@code else if}
 *       sibling), verified against a DOUBLE oracle (same op, DOUBLE dtype, same rounded input) via singular
 *       values, {@code U}/{@code V} orthonormality and {@code U diag(S) V^T} reconstruction.</li>
 *   <li>Does the same for shapes whose column count exceeds {@code switchNum}, which forces
 *       divide-and-conquer recursion down to leaves -- the leaf path is the other {@code JacobiSVD}
 *       construction site, and the leaf's view is always tall ({@code n+1} rows, {@code n} columns; see
 *       {@code svd.cpp:764}), so this specifically exercises the {@code _rows > _cols} branch at the leaf.</li>
 *   <li>Directly requests the combination that would trigger the guarded overrun --
 *       {@code fullUV=true} with {@code computeUV=false} -- through the public op's raw int-args
 *       ({@code new Svd(input, true, false, switchNum)}), for both orientations, and asserts it is sanitized
 *       safely (one output, matching singular values, no exception) rather than silently assuming the op's
 *       own guard (point 1 above) is correct.</li>
 *   <li>Places input and (separately) preallocated {@code S}/{@code U}/{@code V} outputs as interior views
 *       of larger sentinel-filled parent buffers and asserts every element outside each view is still the
 *       sentinel after the op runs -- a direct regression check against a write sized for the full matrix
 *       landing in a buffer that only had room for a column, for a direct-path shape and a
 *       divide-and-conquer shape.</li>
 * </ul>
 */
@NativeTag
@Tag(TagNames.CUSTOM_FUNCTIONALITY)
@DisplayName("JacobiSVD fullUV/calcU/calcV guard (jacobiSVD.cpp evalData)")
public class JacobiSvdFullUvGuardTest extends BaseNd4jTestWithBackends {

    private static final double SENTINEL = -987654.0;

    private static INDArray randomMatrix(long seed, int rows, int cols) {
        Random r = new Random(seed);
        double[] flat = new double[rows * cols];
        for (int i = 0; i < flat.length; i++) {
            flat[i] = r.nextGaussian() * 3.0;
        }
        return Nd4j.createFromArray(flat).reshape('c', rows, cols);
    }

    /** The double value an array of {@code dtype} would hold after one round-trip through that dtype --
     * i.e. the exact (already-rounded) input the production op itself will see. */
    private static INDArray roundTrip(INDArray doubleMatrix, DataType dtype) {
        return doubleMatrix.castTo(dtype).castTo(DataType.DOUBLE);
    }

    private static void assertOrthonormalColumns(INDArray mat, double tol, String label) {
        INDArray cast = mat.castTo(DataType.DOUBLE);
        int k = (int) cast.size(1);
        INDArray gram = cast.transpose().mmul(cast);
        INDArray eye = Nd4j.eye(k).castTo(DataType.DOUBLE);
        double err = gram.sub(eye).norm2Number().doubleValue();
        assertTrue(err < tol, label + ": |M^T M - I| = " + err + " (tol " + tol + ")");
    }

    private static void assertReconstructs(INDArray inputDouble, INDArray s, INDArray u, INDArray v, int k,
                                            double tol, String label) {
        INDArray sd = s.castTo(DataType.DOUBLE);
        INDArray ud = u.castTo(DataType.DOUBLE).get(NDArrayIndex.all(), NDArrayIndex.interval(0, k));
        INDArray vd = v.castTo(DataType.DOUBLE).get(NDArrayIndex.all(), NDArrayIndex.interval(0, k));
        INDArray reconstructed = ud.mulRowVector(sd).mmul(vd.transpose());
        double err = reconstructed.sub(inputDouble).norm2Number().doubleValue();
        double scale = Math.max(1.0, inputDouble.norm2Number().doubleValue());
        assertTrue(err < tol * scale, label + ": |UdiagSV^T - A| = " + err + " (tol " + (tol * scale) + ")");
    }

    /**
     * Runs {@code svd} at {@code dtype} and at DOUBLE on the same (dtype-rounded) input, and checks the
     * dtype run's singular values against the DOUBLE run (the oracle), plus orthonormality and
     * reconstruction of the dtype run's own U/V. {@code tol} is a small multiple of the dtype's relative
     * machine epsilon.
     */
    private void runAndVerify(DataType dtype, int rows, int cols, int switchNum, boolean fullUV, long seed,
                              String label) {
        INDArray roundedDouble = roundTrip(randomMatrix(seed, rows, cols), dtype);
        int k = Math.min(rows, cols);

        INDArray[] oracle = Nd4j.exec(new Svd(roundedDouble.dup('c'), fullUV, true, switchNum));
        INDArray[] actual = Nd4j.exec(new Svd(roundedDouble.castTo(dtype).dup('c'), fullUV, true, switchNum));

        assertEquals(3, actual.length, label + ": calcUV=true must return 3 outputs (S, U, V)");
        assertEquals(dtype, actual[0].dataType(), label + ": S dtype");
        assertEquals(dtype, actual[1].dataType(), label + ": U dtype");
        assertEquals(dtype, actual[2].dataType(), label + ": V dtype");

        if (fullUV) {
            assertEquals(rows, actual[1].size(0), label + ": full U rows");
            assertEquals(rows, actual[1].size(1), label + ": full U cols");
            assertEquals(cols, actual[2].size(0), label + ": full V rows");
            assertEquals(cols, actual[2].size(1), label + ": full V cols");
        } else {
            assertEquals(rows, actual[1].size(0), label + ": thin U rows");
            assertEquals(k, actual[1].size(1), label + ": thin U cols");
            assertEquals(cols, actual[2].size(0), label + ": thin V rows");
            assertEquals(k, actual[2].size(1), label + ": thin V cols");
        }

        double sMax = oracle[0].getDouble(0);
        // DOUBLE runs are the oracle itself on identical data (bit-reproducible on a given backend for a
        // deterministic, non-concurrent algorithm); the tolerance is still many orders tighter than the
        // FLOAT case, just not zero, to tolerate reduction-order differences between the two separate
        // kernel launches (oracle vs actual) on GPU.
        double tol = (dtype == DataType.DOUBLE ? 1e4 : 300) * Math.pow(2, dtype == DataType.DOUBLE ? -52 : -23);
        for (int i = 0; i < k; i++) {
            double expected = oracle[0].getDouble(i);
            double got = actual[0].getDouble(i);
            assertEquals(expected, got, tol * Math.max(1.0, sMax), label + ": singular value[" + i + "]");
        }

        double matTol = tol * 50;
        assertOrthonormalColumns(actual[1].get(NDArrayIndex.all(), NDArrayIndex.interval(0, k)), matTol,
                label + " U (first " + k + " columns)");
        assertOrthonormalColumns(actual[2].get(NDArrayIndex.all(), NDArrayIndex.interval(0, k)), matTol,
                label + " V (first " + k + " columns)");
        assertReconstructs(roundedDouble, actual[0], actual[1], actual[2], k, matTol, label);
    }

    // ─────────────── direct JacobiSVD path (cols <= switchNum): both QR branches ───────────────

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("tall, direct path, fullUV=true (rows>cols guarded branch), FLOAT vs DOUBLE oracle")
    public void directPathTallFullUvFloat(Nd4jBackend backend) {
        runAndVerify(DataType.FLOAT, 11, 5, 16, true, 101L, "tall/direct/fullUV/FLOAT");
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("tall, direct path, fullUV=true (rows>cols guarded branch), DOUBLE self-consistency")
    public void directPathTallFullUvDouble(Nd4jBackend backend) {
        runAndVerify(DataType.DOUBLE, 11, 5, 16, true, 101L, "tall/direct/fullUV/DOUBLE");
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("wide, direct path, fullUV=true (rows<cols guarded branch), FLOAT vs DOUBLE oracle")
    public void directPathWideFullUvFloat(Nd4jBackend backend) {
        runAndVerify(DataType.FLOAT, 5, 11, 16, true, 102L, "wide/direct/fullUV/FLOAT");
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("wide, direct path, fullUV=true (rows<cols guarded branch), DOUBLE self-consistency")
    public void directPathWideFullUvDouble(Nd4jBackend backend) {
        runAndVerify(DataType.DOUBLE, 5, 11, 16, true, 102L, "wide/direct/fullUV/DOUBLE");
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("tall, direct path, fullUV=false (rows>cols 'else if' sibling), FLOAT vs DOUBLE oracle")
    public void directPathTallThinFloat(Nd4jBackend backend) {
        runAndVerify(DataType.FLOAT, 11, 5, 16, false, 103L, "tall/direct/thin/FLOAT");
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("wide, direct path, fullUV=false (rows<cols 'else if' sibling), FLOAT vs DOUBLE oracle")
    public void directPathWideThinFloat(Nd4jBackend backend) {
        runAndVerify(DataType.FLOAT, 5, 11, 16, false, 104L, "wide/direct/thin/FLOAT");
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("square, direct path, fullUV=true (diagonal branch, no guard), FLOAT vs DOUBLE oracle")
    public void directPathSquareFullUvFloat(Nd4jBackend backend) {
        runAndVerify(DataType.FLOAT, 7, 7, 16, true, 105L, "square/direct/fullUV/FLOAT");
    }

    // ─────────────── divide-and-conquer path (cols > switchNum): leaf is always tall ───────────────

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("tall, divide-and-conquer path, fullUV=true (leaf hits rows>cols), FLOAT vs DOUBLE oracle")
    public void divideAndConquerTallFullUvFloat(Nd4jBackend backend) {
        runAndVerify(DataType.FLOAT, 70, 40, 16, true, 106L, "tall/DC/fullUV/FLOAT");
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("tall, divide-and-conquer path, fullUV=true (leaf hits rows>cols), DOUBLE self-consistency")
    public void divideAndConquerTallFullUvDouble(Nd4jBackend backend) {
        runAndVerify(DataType.DOUBLE, 70, 40, 16, true, 106L, "tall/DC/fullUV/DOUBLE");
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("wide, divide-and-conquer path (internally transposed tall), fullUV=true, FLOAT vs DOUBLE")
    public void divideAndConquerWideFullUvFloat(Nd4jBackend backend) {
        runAndVerify(DataType.FLOAT, 40, 70, 16, true, 107L, "wide/DC/fullUV/FLOAT");
    }

    // ─────────────── fullUV=true requested with computeUV=false: the "impossible combo" ───────────────

    private void assertFullUvWithComputeUvFalseIsSanitized(int rows, int cols, String label) {
        INDArray roundedDouble = roundTrip(randomMatrix(555L, rows, cols), DataType.FLOAT);
        int switchNum = 16;

        INDArray[] oracle = Nd4j.exec(new Svd(roundedDouble.dup('c').castTo(DataType.FLOAT), true, true, switchNum));

        // The exact combination the QR-preconditioning guard makes safe: fullUV
        // requested true while computeUV (calcUV) is false. svd.cpp:41 sanitizes fullUV to false before
        // the helper is ever reached, so this must come back as a single S output, matching the computeUV=
        // false shape, and must not throw.
        INDArray[] actual = Nd4j.exec(new Svd(roundedDouble.dup('c').castTo(DataType.FLOAT), true, false, switchNum));

        assertEquals(1, actual.length, label + ": fullUV=true with computeUV=false must sanitize to a single S output");
        int k = Math.min(rows, cols);
        assertEquals(k, actual[0].size(0), label + ": S shape");
        double tol = 300 * Math.pow(2, -23) * Math.max(1.0, oracle[0].getDouble(0));
        for (int i = 0; i < k; i++) {
            assertEquals(oracle[0].getDouble(i), actual[0].getDouble(i), tol,
                    label + ": singular value[" + i + "] must be unaffected by computeUV");
        }
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("tall: fullUV=true + computeUV=false is sanitized to S-only, not a crash")
    public void fullUvWithComputeUvFalseTall(Nd4jBackend backend) {
        assertFullUvWithComputeUvFalseIsSanitized(11, 5, "tall/fullUV+!computeUV");
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("wide: fullUV=true + computeUV=false is sanitized to S-only, not a crash")
    public void fullUvWithComputeUvFalseWide(Nd4jBackend backend) {
        assertFullUvWithComputeUvFalseIsSanitized(5, 11, "wide/fullUV+!computeUV");
    }

    // ─────────────── guard bands: inputs/outputs as views inside sentinel-filled parents ───────────────

    private static void assertMargin2DUnchanged(INDArray parent, long padRows, long padCols, long innerRows,
                                                 long innerCols, String label) {
        INDArray flat = parent.dup('c');
        for (long r = 0; r < flat.size(0); r++) {
            for (long c = 0; c < flat.size(1); c++) {
                boolean inside = r >= padRows && r < padRows + innerRows && c >= padCols && c < padCols + innerCols;
                if (!inside) {
                    double v = flat.getDouble(r, c);
                    assertEquals(SENTINEL, v, 0.0,
                            label + ": margin at [" + r + "," + c + "] was overwritten (got " + v + ")");
                }
            }
        }
    }

    private static void assertMargin1DUnchanged(INDArray parent, long pad, long inner, String label) {
        INDArray flat = parent.dup('c');
        for (long i = 0; i < flat.length(); i++) {
            boolean inside = i >= pad && i < pad + inner;
            if (!inside) {
                double v = flat.getDouble(i);
                assertEquals(SENTINEL, v, 0.0,
                        label + ": margin at [" + i + "] was overwritten (got " + v + ")");
            }
        }
    }

    /**
     * Input and preallocated S/U/V outputs are all interior views of larger sentinel-filled parents. This
     * is a direct regression probe against a write sized for the full matrix landing in a buffer that only
     * had room for a column. {@code switchNum} is fixed at
     * {@link Svd#DEFAULT_SWITCHNUM} by the preallocated-output constructor; {@code rows}/{@code cols} below
     * are chosen on either side of it to cover both the direct path and divide-and-conquer.
     */
    private void guardBandCase(int rows, int cols, DataType dtype, String label) {
        int pad = 3;
        int k = Math.min(rows, cols);

        INDArray inputParent = Nd4j.valueArrayOf(new long[]{rows + 2L * pad, cols + 2L * pad}, SENTINEL, dtype);
        INDArray inputView = inputParent.get(NDArrayIndex.interval(pad, pad + rows), NDArrayIndex.interval(pad, pad + cols));
        INDArray roundedDouble = roundTrip(randomMatrix(909L, rows, cols), dtype);
        inputView.assign(roundedDouble.castTo(dtype));

        INDArray sParent = Nd4j.valueArrayOf(new long[]{k + 2L * pad}, SENTINEL, dtype);
        INDArray sView = sParent.get(NDArrayIndex.interval(pad, pad + k));

        INDArray uParent = Nd4j.valueArrayOf(new long[]{rows + 2L * pad, rows + 2L * pad}, SENTINEL, dtype);
        INDArray uView = uParent.get(NDArrayIndex.interval(pad, pad + rows), NDArrayIndex.interval(pad, pad + rows));

        INDArray vParent = Nd4j.valueArrayOf(new long[]{cols + 2L * pad, cols + 2L * pad}, SENTINEL, dtype);
        INDArray vView = vParent.get(NDArrayIndex.interval(pad, pad + cols), NDArrayIndex.interval(pad, pad + cols));

        Nd4j.exec(new Svd(inputView, true, sView, uView, vView));
        Nd4j.getExecutioner().commit();

        assertMargin2DUnchanged(inputParent, pad, pad, rows, cols, label + " input");
        assertMargin1DUnchanged(sParent, pad, k, label + " S");
        assertMargin2DUnchanged(uParent, pad, pad, rows, rows, label + " U");
        assertMargin2DUnchanged(vParent, pad, pad, cols, cols, label + " V");

        double tol = (dtype == DataType.DOUBLE ? 50 : 300) * Math.pow(2, dtype == DataType.DOUBLE ? -52 : -23);
        assertOrthonormalColumns(uView.get(NDArrayIndex.all(), NDArrayIndex.interval(0, k)), tol * 50,
                label + " U (guard-band case)");
        assertOrthonormalColumns(vView.get(NDArrayIndex.all(), NDArrayIndex.interval(0, k)), tol * 50,
                label + " V (guard-band case)");
        assertReconstructs(roundedDouble, sView, uView, vView, k, tol * 50, label + " (guard-band case)");
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("guard bands: tall, direct path (cols < DEFAULT_SWITCHNUM), FLOAT")
    public void guardBandTallDirectPath(Nd4jBackend backend) {
        guardBandCase(9, 5, DataType.FLOAT, "guardband/tall/direct");
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("guard bands: wide, direct path (cols < DEFAULT_SWITCHNUM), FLOAT")
    public void guardBandWideDirectPath(Nd4jBackend backend) {
        guardBandCase(5, 9, DataType.FLOAT, "guardband/wide/direct");
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("guard bands: wide, divide-and-conquer path (cols > DEFAULT_SWITCHNUM=128), FLOAT")
    public void guardBandWideDivideAndConquer(Nd4jBackend backend) {
        guardBandCase(40, 150, DataType.FLOAT, "guardband/wide/DC");
    }
}
