/* ******************************************************************************
 * This program and the accompanying materials are made available under the
 * terms of the Apache License, Version 2.0 which is available at
 * https://www.apache.org/licenses/LICENSE-2.0.
 * SPDX-License-Identifier: Apache-2.0
 ******************************************************************************/
package org.eclipse.deeplearning4j.nd4j.linalg.lapack;

import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.parallel.Isolated;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.EnumSource;
import org.nd4j.linalg.api.blas.Lapack;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.nativeblas.NativeOps;
import org.nd4j.nativeblas.NativeOpsHolder;

import static org.junit.jupiter.api.Assertions.*;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * Without peer access, device memory is addressable only from its own device, so each cuSOLVER call
 * must take its workspace from the device its solver runs on, not from device 0.
 */
@Tag("cuda-only")
@Isolated("Changes native thread device")
public class CudaLapackSecondDeviceTest {
    private static final int DEVICE = 1;

    @ParameterizedTest
    @EnumSource(value = DataType.class, names = {"FLOAT", "DOUBLE"})
    void factorizationsRunOnTheSecondDevice(DataType type) {
        NativeOps ops = twoDeviceOps();
        int callerDevice = Nd4j.getAffinityManager().getDeviceForCurrentThread();
        Nd4j.getAffinityManager().setDeviceForCurrentThread(DEVICE);
        try {
            assertEquals(DEVICE, ops.getDevice());
            Lapack lapack = Nd4j.getNDArrayFactory().lapack();
            double eps = type == DataType.FLOAT ? 1e-4 : 1e-10;

            INDArray lu = Nd4j.linspace(1, 9, 9, type).reshape(3, 3);
            lapack.getrf(lu);
            assertClose(matrix(type, new double[][] {{7, 8, 9}, {1 / 7.0, 6 / 7.0, 12 / 7.0}, {4 / 7.0, 0.5, 0}}),
                    lu, eps, "getrf");

            INDArray cholesky = matrix(type, new double[][] {{4, 2}, {2, 3}});
            lapack.potrf(cholesky, true);
            assertClose(matrix(type, new double[][] {{2, 0}, {1, Math.sqrt(2)}}), cholesky, eps, "potrf");

            INDArray diagonal = matrix(type, new double[][] {{1, 0, 0}, {0, 2, 0}, {0, 0, 3}});
            INDArray singularValues = Nd4j.create(type, 3);
            lapack.gesvd(diagonal, singularValues, null, null);
            assertClose(vector(type, 3, 2, 1), singularValues, eps, "gesvd");

            INDArray tridiagonal = matrix(type, new double[][] {{2, -1, 0}, {-1, 2, -1}, {0, -1, 2}});
            INDArray eigenvalues = Nd4j.create(type, 3);
            assertEquals(0, lapack.syev('V', 'U', tridiagonal, eigenvalues));
            assertClose(vector(type, 2 - Math.sqrt(2), 2, 2 + Math.sqrt(2)), eigenvalues, eps, "syev");

            INDArray tall = matrix(type, new double[][] {{1, 2, 3}, {4, 5, 6}, {7, 8, 10}, {1, 0, 1}});
            INDArray q = tall.dup();
            INDArray r = Nd4j.create(type, 3, 3);
            lapack.geqrf(q, r);
            assertClose(tall, q.mmul(r), 10 * eps, "geqrf Q*R");

            ops.streamSynchronize(ops.lcExecutionStream(ops.defaultLaunchContext()));
            assertEquals(0, ops.lastErrorCode(), ops::lastErrorMessage);
        } finally {
            Nd4j.getAffinityManager().setDeviceForCurrentThread(callerDevice);
        }
    }

    /** The workspace must go back to the second device's pool; syevd's for n = 1024 is about 16 MiB. */
    @Test
    void eigenSolverReturnsItsWorkspaceToTheSecondDevice() {
        NativeOps ops = twoDeviceOps();
        assumeTrue(ops.isMemoryPoolEnabled(), "Needs the CUDA memory pool to count device allocations");
        int callerDevice = Nd4j.getAffinityManager().getDeviceForCurrentThread();
        Nd4j.getAffinityManager().setDeviceForCurrentThread(DEVICE);
        try {
            assertEquals(DEVICE, ops.getDevice());
            int n = 1024;
            INDArray symmetric = CudaLapackWorkspaceTest.symmetricMatrix(n);
            INDArray a = symmetric.dup('f');
            INDArray eigenvalues = Nd4j.create(DataType.DOUBLE, n);
            Lapack lapack = Nd4j.getNDArrayFactory().lapack();

            // The first call creates this device's solver handle and puts every operand on the device.
            assertEquals(0, lapack.syev('V', 'U', a, eigenvalues));
            long baseline = CudaLapackWorkspaceTest.poolUsed(ops);
            long worst = 0;
            for (int i = 0; i < CudaLapackWorkspaceTest.CALLS; i++) {
                a.assign(symmetric);
                assertEquals(0, lapack.syev('V', 'U', a, eigenvalues));
                worst = Math.max(worst, CudaLapackWorkspaceTest.poolUsed(ops) - baseline);
            }
            System.out.println("CudaLapackSecondDeviceTest: syev n=" + n + " device " + DEVICE
                    + " pool growth over " + CudaLapackWorkspaceTest.CALLS + " calls: worst " + worst + " bytes");
            assertTrue(worst < CudaLapackWorkspaceTest.LEAK_TOLERANCE, "syev left its workspace in device "
                    + DEVICE + "'s pool: pool grew by " + worst + " bytes after a call");
        } finally {
            Nd4j.getAffinityManager().setDeviceForCurrentThread(callerDevice);
        }
    }

    private static NativeOps twoDeviceOps() {
        assumeTrue("CUDA".equalsIgnoreCase(Nd4j.getExecutioner()
                .getEnvironmentInformation().getProperty("backend")));
        NativeOps ops = NativeOpsHolder.getInstance().getDeviceNativeOps();
        assumeTrue(ops.getAvailableDevices() >= 2, "Needs two CUDA devices");
        return ops;
    }

    private static INDArray matrix(DataType type, double[][] rows) {
        return Nd4j.createFromArray(rows).castTo(type);
    }

    private static INDArray vector(DataType type, double... values) {
        return Nd4j.createFromArray(values).castTo(type);
    }

    private static void assertClose(INDArray expected, INDArray actual, double eps, String routine) {
        assertTrue(expected.equalsWithEps(actual, eps),
                () -> routine + " on device " + DEVICE + ": expected " + expected + " but was " + actual);
    }
}
