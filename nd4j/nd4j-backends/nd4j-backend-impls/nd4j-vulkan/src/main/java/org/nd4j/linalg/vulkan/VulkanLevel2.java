/*
 * SPDX-License-Identifier: Apache-2.0
 */
package org.nd4j.linalg.vulkan;

import org.nd4j.linalg.api.blas.Level2;
import org.nd4j.linalg.api.blas.params.MMulTranspose;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.custom.TriangularSolve;
import org.nd4j.linalg.api.ops.custom.Triu;
import org.nd4j.linalg.api.ops.impl.reduce.Mmul;
import org.nd4j.linalg.factory.Nd4j;

/** Device-backed Level-2 BLAS operations expressed through ND4J primitives. */
final class VulkanLevel2 implements Level2 {
    private static boolean transposed(char trans) {
        return trans == 'T' || trans == 't' || trans == 'C' || trans == 'c';
    }

    private static INDArray triangular(INDArray a, char uplo, char diag) {
        boolean upper = uplo == 'U' || uplo == 'u';
        INDArray out = upper
                ? Nd4j.getExecutioner().exec(new Triu(a, 0))[0]
                : Nd4j.getExecutioner().exec(new Triu(a.transpose(), 0))[0].transpose();
        if (diag == 'U' || diag == 'u') {
            INDArray identity = Nd4j.eye(out.rows()).castTo(out.dataType());
            out = out.mul(Nd4j.onesLike(out).sub(identity)).add(identity);
        }
        return out;
    }

    private static INDArray symmetric(INDArray a, char uplo) {
        INDArray triangular = triangular(a, uplo, 'N');
        INDArray diagonal = triangular.mul(Nd4j.eye(a.rows()).castTo(a.dataType()));
        return triangular.add(triangular.transpose()).sub(diagonal);
    }

    private static INDArray banded(INDArray a, int rows, int columns, int kl, int ku) {
        INDArray matrix = Nd4j.zeros(a.dataType(), rows, columns);
        for (int column = 0; column < columns; column++) {
            int first = Math.max(0, column - ku);
            int last = Math.min(rows - 1, column + kl);
            for (int row = first; row <= last; row++) {
                int bandRow = ku + row - column;
                if (bandRow >= 0 && bandRow < a.rows()) {
                    matrix.putScalar(row, column, a.getDouble(bandRow, column));
                }
            }
        }
        return matrix;
    }

    private static INDArray bandSymmetric(INDArray a, char uplo, int n) {
        int bandwidth = a.rows() - 1;
        boolean upper = uplo == 'U' || uplo == 'u';
        INDArray matrix = Nd4j.zeros(a.dataType(), n, n);
        for (int column = 0; column < n; column++) {
            int first = upper ? Math.max(0, column - bandwidth) : column;
            int last = upper ? column : Math.min(n - 1, column + bandwidth);
            for (int row = first; row <= last; row++) {
                int bandRow = upper ? bandwidth + row - column : row - column;
                double value = a.getDouble(bandRow, column);
                matrix.putScalar(row, column, value);
                matrix.putScalar(column, row, value);
            }
        }
        return matrix;
    }

    private static INDArray bandTriangular(INDArray a, char uplo, char diag) {
        int n = (int) a.columns();
        int bandwidth = a.rows() - 1;
        boolean upper = uplo == 'U' || uplo == 'u';
        INDArray matrix = Nd4j.zeros(a.dataType(), n, n);
        for (int column = 0; column < n; column++) {
            int first = upper ? Math.max(0, column - bandwidth) : column;
            int last = upper ? column : Math.min(n - 1, column + bandwidth);
            for (int row = first; row <= last; row++) {
                int bandRow = upper ? bandwidth + row - column : row - column;
                matrix.putScalar(row, column, a.getDouble(bandRow, column));
            }
        }
        if (diag == 'U' || diag == 'u') {
            INDArray identity = Nd4j.eye(n).castTo(a.dataType());
            matrix = matrix.mul(Nd4j.onesLike(matrix).sub(identity)).add(identity);
        }
        return matrix;
    }

    private static int packedOrder(INDArray packed) {
        long length = packed.length();
        int n = (int) ((Math.sqrt(8.0 * length + 1.0) - 1.0) * 0.5);
        if ((long) n * (n + 1) / 2 != length) {
            throw new IllegalArgumentException("Packed BLAS storage length must be triangular");
        }
        return n;
    }

    private static INDArray unpackPacked(INDArray packed, char uplo, char diag) {
        int n = packedOrder(packed);
        INDArray matrix = Nd4j.zeros(packed.dataType(), n, n);
        long index = 0;
        boolean upper = uplo == 'U' || uplo == 'u';
        for (int column = 0; column < n; column++) {
            int first = upper ? 0 : column;
            int last = upper ? column : n - 1;
            for (int row = first; row <= last; row++) {
                matrix.putScalar(row, column, packed.getDouble(index++));
            }
        }
        if (diag == 'U' || diag == 'u') {
            INDArray identity = Nd4j.eye(n).castTo(packed.dataType());
            matrix = matrix.mul(Nd4j.onesLike(matrix).sub(identity)).add(identity);
        }
        return matrix;
    }

    private static void packSymmetric(INDArray matrix, INDArray packed, char uplo) {
        int n = packedOrder(packed);
        long index = 0;
        boolean upper = uplo == 'U' || uplo == 'u';
        for (int column = 0; column < n; column++) {
            int first = upper ? 0 : column;
            int last = upper ? column : n - 1;
            for (int row = first; row <= last; row++) {
                packed.putScalar(index++, matrix.getDouble(row, column));
            }
        }
    }

    private static void assignTriangle(INDArray target, INDArray value, char uplo) {
        boolean upper = uplo == 'U' || uplo == 'u';
        INDArray ones = Nd4j.onesLike(target);
        INDArray mask = upper
                ? Nd4j.getExecutioner().exec(new Triu(ones, 0))[0]
                : Nd4j.getExecutioner().exec(new Triu(ones.transpose(), 0))[0].transpose();
        target.assign(target.mul(ones.sub(mask)).add(value.mul(mask)));
    }

    private static INDArray mmul(INDArray a, INDArray b) {
        return Nd4j.getExecutioner().exec(new Mmul(
                a, b, null, 1.0, 0.0, MMulTranspose.allFalse()))[0];
    }

    private static void gemvImpl(char trans, double alpha, INDArray a, INDArray x,
                                 double beta, INDArray y) {
        INDArray matrix = transposed(trans) ? a.transpose() : a;
        INDArray result = mmul(matrix, x.reshape(x.length(), 1)).reshape(y.shape());
        INDArray scaled = alpha == 0.0 ? Nd4j.zerosLike(result)
                : (alpha == 1.0 ? result : result.mul(alpha));
        if (beta == 0.0) {
            // BLAS contract: beta == 0 must not read y (which may be uninitialized and hold NaN/Inf bit patterns).
            y.assign(scaled);
        } else {
            y.assign(scaled.add(beta == 1.0 ? y : y.mul(beta)));
        }
    }

    @Override
    public void gemv(char order, char transA, double alpha, INDArray a, INDArray x,
                     double beta, INDArray y) {
        gemvImpl(transA, alpha, a, x, beta, y);
    }

    @Override
    public void gbmv(char order, char transA, int kl, int ku, double alpha,
                     INDArray a, INDArray x, double beta, INDArray y) {
        boolean transpose = transposed(transA);
        int rows = transpose ? (int) x.length() : (int) y.length();
        int columns = transpose ? (int) y.length() : (int) x.length();
        gemvImpl(transA, alpha, banded(a, rows, columns, kl, ku), x, beta, y);
    }

    @Override
    public void ger(char order, double alpha, INDArray x, INDArray y, INDArray a) {
        INDArray update = mmul(x.reshape(x.length(), 1), y.reshape(1, y.length())).mul(alpha);
        a.assign(a.add(update));
    }

    @Override
    public void sbmv(char order, char uplo, double alpha, INDArray a, INDArray x,
                     double beta, INDArray y) {
        gemvImpl('N', alpha, bandSymmetric(a, uplo, (int) x.length()), x, beta, y);
    }

    @Override
    public void spmv(char order, char uplo, double alpha, INDArray ap, INDArray x,
                     double beta, INDArray y) {
        gemvImpl('N', alpha, unpackPacked(ap, uplo, 'N'), x, beta, y);
    }

    @Override
    public void spr(char order, char uplo, double alpha, INDArray x, INDArray ap) {
        INDArray matrix = unpackPacked(ap, uplo, 'N');
        INDArray update = mmul(x.reshape(x.length(), 1), x.reshape(1, x.length())).mul(alpha);
        packSymmetric(matrix.add(update), ap, uplo);
    }

    @Override
    public void spr2(char order, char uplo, double alpha, INDArray x, INDArray y, INDArray a) {
        INDArray matrix = unpackPacked(a, uplo, 'N');
        INDArray update = mmul(x.reshape(x.length(), 1), y.reshape(1, y.length()))
                .add(mmul(y.reshape(y.length(), 1), x.reshape(1, x.length()))).mul(alpha);
        packSymmetric(matrix.add(update), a, uplo);
    }

    @Override
    public void symv(char order, char uplo, double alpha, INDArray a, INDArray x,
                     double beta, INDArray y) {
        gemvImpl('N', alpha, symmetric(a, uplo), x, beta, y);
    }

    @Override
    public void syr(char order, char uplo, int n, double alpha, INDArray x, INDArray a) {
        INDArray update = mmul(x.reshape(x.length(), 1), x.reshape(1, x.length())).mul(alpha);
        assignTriangle(a, a.add(update), uplo);
    }

    @Override
    public void syr2(char order, char uplo, double alpha, INDArray x, INDArray y, INDArray a) {
        INDArray update = mmul(x.reshape(x.length(), 1), y.reshape(1, y.length()))
                .add(mmul(y.reshape(y.length(), 1), x.reshape(1, x.length()))).mul(alpha);
        assignTriangle(a, a.add(update), uplo);
    }

    @Override
    public void tbmv(char order, char uplo, char transA, char diag, INDArray a, INDArray x) {
        gemvImpl(transA, 1.0, bandTriangular(a, uplo, diag), x, 0.0, x);
    }

    @Override
    public void tbsv(char order, char uplo, char transA, char diag, INDArray a, INDArray x) {
        INDArray result = Nd4j.getExecutioner().exec(new TriangularSolve(
                bandTriangular(a, uplo, diag), x, uplo == 'L' || uplo == 'l', transposed(transA)))[0];
        x.assign(result);
    }

    @Override
    public void tpmv(char order, char uplo, char transA, char diag, INDArray ap, INDArray x) {
        gemvImpl(transA, 1.0, unpackPacked(ap, uplo, diag), x, 0.0, x);
    }

    @Override
    public void tpsv(char order, char uplo, char transA, char diag, INDArray ap, INDArray x) {
        trsv(order, uplo, transA, diag, unpackPacked(ap, uplo, diag), x);
    }

    @Override
    public void trmv(char order, char uplo, char transA, char diag, INDArray a, INDArray x) {
        tbmv(order, uplo, transA, diag, a, x);
    }

    @Override
    public void trsv(char order, char uplo, char transA, char diag, INDArray a, INDArray x) {
        INDArray result = Nd4j.getExecutioner().exec(new TriangularSolve(
                triangular(a, uplo, diag), x, uplo == 'L' || uplo == 'l', transposed(transA)))[0];
        x.assign(result);
    }
}
