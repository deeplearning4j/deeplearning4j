/* ******************************************************************************
 * This program and the accompanying materials are made available under the
 * terms of the Apache License, Version 2.0 which is available at
 * https://www.apache.org/licenses/LICENSE-2.0.
 * SPDX-License-Identifier: Apache-2.0
 ******************************************************************************/
package org.eclipse.deeplearning4j.nd4j.linalg.lapack;

import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.EnumSource;
import org.nd4j.linalg.api.blas.BlasException;
import org.nd4j.linalg.api.blas.impl.BaseLapack;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Nd4j;

import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * {@link BaseLapack#getri} on the CPU (nd4j-native) backend: invert a matrix from a prior
 * {@code getrf} LU factorization via LAPACKE_sgetri/LAPACKE_dgetri. Runs only against the CPU
 * backend -- the CUDA backend's getri contract (cusolverDn{S,D}getrs against an identity
 * right-hand side) is covered by {@code CudaLapackWorkspaceTest}.
 */
public class CpuLapackGetriTest {

    @ParameterizedTest
    @EnumSource(value = DataType.class, names = {"FLOAT", "DOUBLE"})
    void getriInvertsAMatrixFromItsLuFactors(DataType type) {
        assumeCpu();
        double eps = type == DataType.FLOAT ? 1e-4 : 1e-10;

        INDArray a = Nd4j.createFromArray(new double[][] {{4, 3}, {6, 3}}).castTo(type).dup('f');
        INDArray knownInverse = Nd4j.createFromArray(new double[][] {{-0.5, 0.5}, {1.0, -2.0 / 3.0}}).castTo(type);

        BaseLapack lapack = (BaseLapack) Nd4j.getNDArrayFactory().lapack();
        INDArray ipivArr = lapack.getrf(a);
        int[] ipiv = new int[(int) ipivArr.length()];
        for (int i = 0; i < ipiv.length; i++) {
            ipiv[i] = ipivArr.getInt(i);
        }

        lapack.getri(2, a, 2, ipiv, null, 0, 0);

        assertTrue(a.equalsWithEps(knownInverse, eps), () -> "getri result " + a + " != known inverse " + knownInverse);

        INDArray identityCheck = Nd4j.createFromArray(new double[][] {{4, 3}, {6, 3}}).castTo(type).mmul(a);
        assertTrue(identityCheck.equalsWithEps(Nd4j.eye(2).castTo(type), eps),
                () -> "A * A^-1 != I: " + identityCheck);
    }

    @ParameterizedTest
    @EnumSource(value = DataType.class, names = {"FLOAT", "DOUBLE"})
    void getriOnASingularMatrixThrows(DataType type) {
        assumeCpu();
        INDArray singular = Nd4j.createFromArray(new double[][] {{1, 2}, {2, 4}}).castTo(type).dup('f');

        BaseLapack lapack = (BaseLapack) Nd4j.getNDArrayFactory().lapack();
        INDArray ipivArr = lapack.getrf(singular);
        int[] ipiv = new int[(int) ipivArr.length()];
        for (int i = 0; i < ipiv.length; i++) {
            ipiv[i] = ipivArr.getInt(i);
        }

        assertThrows(BlasException.class, () -> lapack.getri(2, singular, 2, ipiv, null, 0, 0));
    }

    private static void assumeCpu() {
        assumeTrue(!"CUDA".equalsIgnoreCase(Nd4j.getExecutioner()
                .getEnvironmentInformation().getProperty("backend")), "CPU-only getri test");
    }
}
