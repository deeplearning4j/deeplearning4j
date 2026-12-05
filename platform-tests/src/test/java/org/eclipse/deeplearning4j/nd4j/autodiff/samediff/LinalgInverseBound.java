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
 * The normwise forward-error bound of a matrix inverse computed by LU with partial pivoting, the analogue of
 * {@link MatmulContractionBound} for a LINEAR_SOLVE row whose COVERAGE_BUILD_LINALG kind is INVERSE:
 *
 * <pre>   |x_ij - r_ij| &lt;= c_n * u * kappa_inf(A) * ||A^-1||_inf,   c_n = 2 n^2</pre>
 *
 * per batch matrix A of order n, with {@code r} the reference inverse, {@code u} the result type's unit roundoff and
 * {@code kappa_inf(A) = ||A||_inf ||A^-1||_inf}. An element's error is at most the error matrix's infinity norm, which
 * the normwise bound {@code ||X - A^-1|| / ||A^-1|| <= c_n u kappa(A)} caps; {@code c_n = 2 n^2} is the constant the
 * coordinator ruled (4206d6a2) for the eliminations, the two substitutions and a small pivot growth at the sample's
 * order. The bound grows with the conditioning, so an ill-conditioned input is held to what LUP can deliver, never to
 * bit-exactness.
 */
public final class LinalgInverseBound {

    /** linalgOpKindName(LinalgOpKind::INVERSE) (LinalgContract.cpp), the COVERAGE_BUILD_LINALG kind this bound is for. */
    public static final String INVERSE = "matrix_inverse";

    private LinalgInverseBound() {
    }

    /** The bound's constant at order {@code n}: 2 n^2. */
    static double constant(int n) {
        return 2.0 * n * n;
    }

    /**
     * One bound per batch matrix of {@code matrices} ([..., n, n]): {@code c_n u ||A||_inf ||A^-1||_inf^2}, with
     * {@code ||A^-1||_inf} read from {@code reference}, the same batch's reference inverse.
     */
    public static double[] batchBounds(INDArray matrices, INDArray reference, double unitRoundoff) {
        final long[] shape = matrices.shape();
        if (shape.length < 2 || shape[shape.length - 1] != shape[shape.length - 2])
            throw new IllegalArgumentException("an inverse's input is a batch of square matrices, got shape "
                    + Arrays.toString(shape));
        final int n = (int) shape[shape.length - 1];
        final double[] a = matrices.castTo(DataType.DOUBLE).dup('c').data().asDouble();
        final double[] r = reference.castTo(DataType.DOUBLE).dup('c').data().asDouble();
        if (a.length != r.length)
            throw new IllegalArgumentException("an inverse has its input's shape: " + a.length + " input elements, "
                    + r.length + " inverse elements");
        final int matrixElements = n * n;
        final int batches = matrixElements == 0 ? 0 : a.length / matrixElements;
        final double[] bounds = new double[batches];
        for (int b = 0; b < batches; b++) {
            final double normA = infinityNorm(a, b * matrixElements, n);
            final double normInverse = infinityNorm(r, b * matrixElements, n);
            bounds[b] = constant(n) * unitRoundoff * normA * normInverse * normInverse;
        }
        return bounds;
    }

    /** The infinity norm (largest absolute row sum) of the row-major n x n matrix at {@code offset}. */
    static double infinityNorm(double[] values, int offset, int n) {
        double norm = 0.0;
        for (int row = 0; row < n; row++) {
            double sum = 0.0;
            for (int col = 0; col < n; col++) sum += Math.abs(values[offset + row * n + col]);
            norm = Math.max(norm, sum);
        }
        return norm;
    }
}
