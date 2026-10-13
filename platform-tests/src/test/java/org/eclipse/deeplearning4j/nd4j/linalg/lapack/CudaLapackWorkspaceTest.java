/* ******************************************************************************
 * This program and the accompanying materials are made available under the
 * terms of the Apache License, Version 2.0 which is available at
 * https://www.apache.org/licenses/LICENSE-2.0.
 * SPDX-License-Identifier: Apache-2.0
 ******************************************************************************/
package org.eclipse.deeplearning4j.nd4j.linalg.lapack;

import org.bytedeco.javacpp.LongPointer;
import org.bytedeco.javacpp.Pointer;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.parallel.Isolated;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.CsvSource;
import org.nd4j.linalg.api.blas.BlasException;
import org.nd4j.linalg.api.blas.Lapack;
import org.nd4j.linalg.api.blas.impl.BaseLapack;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.nativeblas.NativeOps;
import org.nd4j.nativeblas.NativeOpsHolder;

import java.util.Random;

import static org.junit.jupiter.api.Assertions.*;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * The CUDA Lapack routines take their cuSOLVER workspace from {@code mallocDevice}, which the device
 * memory pool serves and counts. Each routine must return that workspace before it returns, including
 * when assembling the solver call throws.
 */
@Tag("cuda-only")
@Isolated("Measures the device memory pool")
public class CudaLapackWorkspaceTest {
    private static final long MIB = 1L << 20;
    // Each call also leaves its int-sized INFO and worksize buffers (and gesvd its rwork) until GC.
    static final long LEAK_TOLERANCE = MIB;
    static final int CALLS = 10;
    private static final int THROWS = 8;

    @Test
    void poolStatisticsCountDeviceAllocations() {
        NativeOps ops = poolOps();
        int device = ops.getDevice();
        long before = poolUsed(ops);
        Pointer block = ops.mallocDevice(16 * MIB, device, 0);
        assertTrue(block != null && !block.isNull(), () -> "mallocDevice failed: " + ops.lastErrorMessage());
        long held;
        try {
            held = poolUsed(ops) - before;
        } finally {
            ops.freeDevice(block, device);
        }
        long left = poolUsed(ops) - before;
        System.out.println("CudaLapackWorkspaceTest: a 16 MiB mallocDevice moved device " + device
                + "'s pool by " + held + " bytes, " + left + " after freeDevice");
        assertTrue(held >= 16 * MIB, "Pool statistics missed a 16 MiB allocation: +" + held + " bytes");
        assertTrue(left < LEAK_TOLERANCE, "Pool still counts a freed 16 MiB allocation: +" + left + " bytes");
    }

    /** syevd's workspace for n = 1024 is about 16 MiB, so a single unreturned workspace is visible. */
    @Test
    void eigenSolverReturnsItsWorkspaceOnEveryCall() {
        NativeOps ops = poolOps();
        int n = 1024;
        INDArray symmetric = symmetricMatrix(n);
        INDArray a = symmetric.dup('f');
        INDArray eigenvalues = Nd4j.create(DataType.DOUBLE, n);
        Lapack lapack = Nd4j.getNDArrayFactory().lapack();

        // The first call creates the solver handle and puts every operand on the device.
        assertEquals(0, lapack.syev('V', 'U', a, eigenvalues));
        long baseline = poolUsed(ops);
        long worst = 0;
        for (int i = 0; i < CALLS; i++) {
            a.assign(symmetric);
            assertEquals(0, lapack.syev('V', 'U', a, eigenvalues));
            worst = Math.max(worst, poolUsed(ops) - baseline);
        }
        long total = poolUsed(ops) - baseline;
        System.out.println("CudaLapackWorkspaceTest: syev n=" + n + " pool growth over " + CALLS
                + " calls: worst " + worst + " bytes, final " + total + " bytes");
        assertTrue(worst < LEAK_TOLERANCE, "syev left its workspace allocated: pool grew by "
                + worst + " bytes after a call (final growth " + total + " bytes)");
    }

    @Test
    void luFactorizationReturnsItsWorkspaceWhenTheSolverCallThrows() {
        NativeOps ops = poolOps();
        int n = 2048;
        BaseLapack lapack = (BaseLapack) Nd4j.getNDArrayFactory().lapack();
        INDArray a = symmetricMatrix(n);
        INDArray info = Nd4j.create(DataType.INT, 1);

        // A null pivot array fails while the solver arguments are built, after the workspace exists.
        // The first throw also puts the operands on the device before the baseline.
        assertThrows(NullPointerException.class, () -> lapack.dgetrf(n, n, a, null, info));
        long baseline = poolUsed(ops);
        for (int i = 0; i < THROWS; i++) {
            assertThrows(NullPointerException.class, () -> lapack.dgetrf(n, n, a, null, info));
        }
        long growth = poolUsed(ops) - baseline;
        System.out.println("CudaLapackWorkspaceTest: dgetrf n=" + n + " pool growth over " + THROWS
                + " failed calls: " + growth + " bytes");
        assertTrue(growth < LEAK_TOLERANCE, "dgetrf kept its workspace when the solver call threw: pool grew by "
                + growth + " bytes over " + THROWS + " calls");
    }

    @Test
    void singularValueDecompositionReturnsItsWorkspaceWhenTheSolverCallThrows() {
        NativeOps ops = poolOps();
        int n = 2048;
        BaseLapack lapack = (BaseLapack) Nd4j.getNDArrayFactory().lapack();
        INDArray a = symmetricMatrix(n);
        INDArray info = Nd4j.create(DataType.INT, 1);
        byte none = (byte) 'N';

        // A null singular-value array fails while the solver arguments are built, after the workspace exists.
        assertThrows(NullPointerException.class,
                () -> lapack.dgesvd(none, none, n, n, a, null, null, null, info));
        long baseline = poolUsed(ops);
        for (int i = 0; i < THROWS; i++) {
            assertThrows(NullPointerException.class,
                    () -> lapack.dgesvd(none, none, n, n, a, null, null, null, info));
        }
        long growth = poolUsed(ops) - baseline;
        System.out.println("CudaLapackWorkspaceTest: dgesvd n=" + n + " pool growth over " + THROWS
                + " failed calls: " + growth + " bytes");
        assertTrue(growth < LEAK_TOLERANCE, "dgesvd kept its workspace when the solver call threw: pool grew by "
                + growth + " bytes over " + THROWS + " calls");
    }

    /** A single row or column has one singular value, its norm, and no superdiagonal for rwork. */
    @ParameterizedTest
    @CsvSource({"3,1,DOUBLE", "1,3,DOUBLE", "3,1,FLOAT", "1,3,FLOAT"})
    void singularValueOfAVector(int rows, int columns, DataType type) {
        assumeCuda();
        INDArray a = Nd4j.createFromArray(new double[] {3, 4, 12}).reshape(rows, columns).castTo(type);
        INDArray s = Nd4j.create(type, 1);
        Nd4j.getNDArrayFactory().lapack().gesvd(a, s, null, null);
        assertEquals(13.0, s.getDouble(0), type == DataType.FLOAT ? 1e-4 : 1e-10);
    }

    /**
     * getrf then getri must recover the known inverse and satisfy A * A^-1 = I, on both devices
     * this box has (no P2P between them, so each must drive its own cuSOLVER handle/context).
     */
    @ParameterizedTest
    @CsvSource({"0,FLOAT", "0,DOUBLE", "1,FLOAT", "1,DOUBLE"})
    void matrixInversionFromLuFactorsMatchesKnownInverse(int device, DataType type) {
        assumeCuda();
        NativeOps ops = NativeOpsHolder.getInstance().getDeviceNativeOps();
        assumeTrue(ops.getAvailableDevices() > device, "Needs device " + device);
        int callerDevice = Nd4j.getAffinityManager().getDeviceForCurrentThread();
        Nd4j.getAffinityManager().setDeviceForCurrentThread(device);
        try {
            double eps = type == DataType.FLOAT ? 1e-4 : 1e-10;
            INDArray a = Nd4j.createFromArray(new double[][] {{4, 3}, {6, 3}}).castTo(type).dup('f');
            INDArray knownInverse =
                    Nd4j.createFromArray(new double[][] {{-0.5, 0.5}, {1.0, -2.0 / 3.0}}).castTo(type);

            BaseLapack lapack = (BaseLapack) Nd4j.getNDArrayFactory().lapack();
            INDArray ipivArr = lapack.getrf(a);
            int[] ipiv = new int[(int) ipivArr.length()];
            for (int i = 0; i < ipiv.length; i++) {
                ipiv[i] = ipivArr.getInt(i);
            }

            lapack.getri(2, a, 2, ipiv, null, 0, 0);

            assertTrue(a.equalsWithEps(knownInverse, eps),
                    () -> "device " + device + " getri result " + a + " != known inverse " + knownInverse);

            INDArray identityCheck = Nd4j.createFromArray(new double[][] {{4, 3}, {6, 3}}).castTo(type).mmul(a);
            assertTrue(identityCheck.equalsWithEps(Nd4j.eye(2).castTo(type), eps),
                    () -> "device " + device + " A * A^-1 != I: " + identityCheck);
        } finally {
            Nd4j.getAffinityManager().setDeviceForCurrentThread(callerDevice);
        }
    }

    /** getrf succeeds (with a warning) on a singular matrix; getri must reject its singular U. */
    @ParameterizedTest
    @CsvSource({"0,FLOAT", "0,DOUBLE", "1,FLOAT", "1,DOUBLE"})
    void matrixInversionOfASingularMatrixThrows(int device, DataType type) {
        assumeCuda();
        NativeOps ops = NativeOpsHolder.getInstance().getDeviceNativeOps();
        assumeTrue(ops.getAvailableDevices() > device, "Needs device " + device);
        int callerDevice = Nd4j.getAffinityManager().getDeviceForCurrentThread();
        Nd4j.getAffinityManager().setDeviceForCurrentThread(device);
        try {
            INDArray singular = Nd4j.createFromArray(new double[][] {{1, 2}, {2, 4}}).castTo(type).dup('f');

            BaseLapack lapack = (BaseLapack) Nd4j.getNDArrayFactory().lapack();
            INDArray ipivArr = lapack.getrf(singular);
            int[] ipiv = new int[(int) ipivArr.length()];
            for (int i = 0; i < ipiv.length; i++) {
                ipiv[i] = ipivArr.getInt(i);
            }

            assertThrows(BlasException.class, () -> lapack.getri(2, singular, 2, ipiv, null, 0, 0));
        } finally {
            Nd4j.getAffinityManager().setDeviceForCurrentThread(callerDevice);
        }
    }

    private static void assumeCuda() {
        assumeTrue("CUDA".equalsIgnoreCase(Nd4j.getExecutioner()
                .getEnvironmentInformation().getProperty("backend")));
    }

    private static NativeOps poolOps() {
        assumeCuda();
        NativeOps ops = NativeOpsHolder.getInstance().getDeviceNativeOps();
        assumeTrue(ops.isMemoryPoolEnabled(), "Needs the CUDA memory pool to count device allocations");
        return ops;
    }

    /** Bytes the current device's pool has handed out, once this thread's queued frees have run. */
    static long poolUsed(NativeOps ops) {
        ops.streamSynchronize(ops.lcExecutionStream(ops.defaultLaunchContext()));
        assertEquals(0, ops.lastErrorCode(), () -> "stream sync failed: " + ops.lastErrorMessage());
        try (LongPointer used = new LongPointer(1); LongPointer reserved = new LongPointer(1)) {
            ops.getMemoryPoolStats(ops.getDevice(), used, reserved);
            return used.get();
        }
    }

    /** Symmetric, so its c- and f-order data are the same; built on the host to leave no device garbage. */
    static INDArray symmetricMatrix(int n) {
        Random random = new Random(12345);
        double[] data = new double[n * n];
        for (int i = 0; i < n; i++) {
            for (int j = i; j < n; j++) {
                double value = random.nextDouble();
                data[i * n + j] = value;
                data[j * n + i] = value;
            }
        }
        return Nd4j.create(data, new long[] {n, n}, 'f');
    }
}
