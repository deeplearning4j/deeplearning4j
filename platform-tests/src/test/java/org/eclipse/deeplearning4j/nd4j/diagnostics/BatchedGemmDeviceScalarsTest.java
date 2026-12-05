/*
 *  ******************************************************************************
 *  *
 *  *
 *  * This program and the accompanying materials are made available under the
 *  * terms of the Apache License, Version 2.0 which is available at
 *  * https://www.apache.org/licenses/LICENSE-2.0.
 *  *
 *  * See the NOTICE file distributed with this work for additional
 *  * information regarding copyright ownership.
 *  * Unless required by applicable law or agreed to in writing, software
 *  * distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
 *  * WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the
 *  * License for the specific language governing permissions and limitations
 *  * under the License.
 *  *
 *  * SPDX-License-Identifier: Apache-2.0
 *  *****************************************************************************
 */

package org.eclipse.deeplearning4j.nd4j.diagnostics;

import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Timeout;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.common.tests.tags.NativeTag;
import org.nd4j.common.tests.tags.TagNames;
import org.nd4j.linalg.BaseNd4jTestWithBackends;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.api.ops.executioner.OpExecutioner;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.factory.Nd4jBackend;

import java.util.ArrayList;
import java.util.List;

import static org.junit.jupiter.api.Assertions.*;

/**
 * {@code batched_gemm} takes alpha and beta as device-resident values.
 *
 * <p>The CUDA helper runs the batched GEMM in {@code CUBLAS_POINTER_MODE_DEVICE} and hands cuBLAS the
 * device addresses of alpha/beta (cast on the device when their dtype differs from the GEMM's scalar
 * type). It used to read them on the host ({@code e<T>(0)}), which forced a device-to-host transfer
 * and host wait per call whenever alpha/beta had just been produced by a device op, and under graph
 * capture baked a stale value into the graph.</p>
 *
 * <ul>
 *   <li>Results match a plain-Java reference {@code C_i = alpha * A_i x B_i} for FLOAT matrices with
 *       FLOAT alpha/beta, and with DOUBLE alpha/beta (device cast to the FLOAT scalar type), on every
 *       backend. The op has no C input: each output starts as an implicit zero C (batched_gemm.cpp
 *       nullifies it), so beta scales that zero and the output's prior content never contributes.</li>
 *   <li>On CUDA, with alpha/beta written by device ops just before the call, the op records no
 *       device-to-host transfer at all.</li>
 * </ul>
 *
 * <p>alpha/beta are length-{@code bS} vectors (entry {@code i} scales batch entry {@code i}), never
 * scalars: a one-element source would make the op's own scalar expansion part of what is measured.</p>
 */
@NativeTag
@Tag(TagNames.SAMEDIFF)
public class BatchedGemmDeviceScalarsTest extends BaseNd4jTestWithBackends {

    private static final int BS = 3;
    private static final int M = 4;
    private static final int K = 5;
    private static final int N = 6;

    @Override
    public char ordering() {
        return 'c';
    }

    private static boolean isCuda() {
        return Nd4j.getExecutioner().type() == OpExecutioner.ExecutionerType.CUDA;
    }

    /** Small integers keep every product and sum exact in FLOAT. */
    private static float[][] matrix(int rows, int cols, int seed, int range) {
        float[][] m = new float[rows][cols];
        for (int r = 0; r < rows; r++) {
            for (int c = 0; c < cols; c++) {
                m[r][c] = ((r * 7 + c * 3 + seed * 5) % (2 * range + 1)) - range;
            }
        }
        return m;
    }

    /**
     * A length-{@link #BS} vector of {@code value} in {@code type}, written by device ops (its host copy
     * is stale on a device backend).
     */
    private static INDArray deviceWrittenVector(DataType type, double value) {
        INDArray v = Nd4j.create(type, BS);
        v.assign(value - 1.0);
        v.addi(1.0);
        return v;
    }

    private static DynamicCustomOp batchedGemm(INDArray alphaArr, INDArray betaArr, INDArray[] aArr, INDArray[] bArr,
                                               INDArray[] cArr) {
        DynamicCustomOp.DynamicCustomOpsBuilder builder = DynamicCustomOp.builder("batched_gemm")
                .addInputs(alphaArr, betaArr);
        builder.addInputs(aArr);
        builder.addInputs(bArr);
        builder.addOutputs(cArr);
        builder.addIntegerArguments(0, 0);
        return builder.build();
    }

    /**
     * Runs batched_gemm once on throwaway operands before anything is measured. The first platform-helper
     * lookup in a process runs every deferred helper provider (PlatformHelperProviders.cpp,
     * runDeferredHelperProviders). On CUDA the cuBLAS/cuSOLVER delegation provider registers the KernelSpec
     * catalog and executes its registration sample probes, reading their values back to the host: thousands of
     * small device-to-host transfers that belong to process initialisation, not to batched_gemm. The counter is
     * process-wide, so the measured call must come after them.
     */
    private static void settleDeferredHelperProviders(DataType scalarType) {
        List<INDArray> arrays = new ArrayList<>();
        try {
            INDArray alphaArr = deviceWrittenVector(scalarType, 1.0);
            INDArray betaArr = deviceWrittenVector(scalarType, 0.0);
            arrays.add(alphaArr);
            arrays.add(betaArr);
            INDArray[] aArr = new INDArray[BS];
            INDArray[] bArr = new INDArray[BS];
            INDArray[] cArr = new INDArray[BS];
            for (int i = 0; i < BS; i++) {
                INDArray aC = Nd4j.createFromArray(matrix(M, K, i, 3));
                INDArray bC = Nd4j.createFromArray(matrix(K, N, i + 11, 2));
                INDArray cC = Nd4j.createFromArray(matrix(M, N, i + 23, 4));
                arrays.add(aC);
                arrays.add(bC);
                arrays.add(cC);
                aArr[i] = aC.dup('f');
                bArr[i] = bC.dup('f');
                cArr[i] = cC.dup('f');
                arrays.add(aArr[i]);
                arrays.add(bArr[i]);
                arrays.add(cArr[i]);
            }
            Nd4j.exec(batchedGemm(alphaArr, betaArr, aArr, bArr, cArr));
        } finally {
            for (INDArray a : arrays) {
                a.close();
            }
        }
    }

    private void runAndCheck(DataType scalarType) {
        final double alpha = 1.5;
        final double beta = 0.5;
        settleDeferredHelperProviders(scalarType);
        List<float[][]> as = new ArrayList<>();
        List<float[][]> bs = new ArrayList<>();
        List<float[][]> cs = new ArrayList<>();
        List<INDArray> arrays = new ArrayList<>();
        try {
            INDArray alphaArr = deviceWrittenVector(scalarType, alpha);
            INDArray betaArr = deviceWrittenVector(scalarType, beta);
            arrays.add(alphaArr);
            arrays.add(betaArr);

            INDArray[] aArr = new INDArray[BS];
            INDArray[] bArr = new INDArray[BS];
            INDArray[] cArr = new INDArray[BS];
            for (int i = 0; i < BS; i++) {
                as.add(matrix(M, K, i, 3));
                bs.add(matrix(K, N, i + 11, 2));
                cs.add(matrix(M, N, i + 23, 4));
                // Column-major, as the op's leading dimensions (rows) describe them; C matches the op's 'f'
                // output descriptor and holds nonzero prior values the op must overwrite, never read.
                INDArray aC = Nd4j.createFromArray(as.get(i));
                INDArray bC = Nd4j.createFromArray(bs.get(i));
                INDArray cC = Nd4j.createFromArray(cs.get(i));
                arrays.add(aC);
                arrays.add(bC);
                arrays.add(cC);
                aArr[i] = aC.dup('f');
                bArr[i] = bC.dup('f');
                cArr[i] = cC.dup('f');
                arrays.add(aArr[i]);
                arrays.add(bArr[i]);
                arrays.add(cArr[i]);
            }

            DynamicCustomOp op = batchedGemm(alphaArr, betaArr, aArr, bArr, cArr);

            HostReadCounter.Snapshot before = HostReadCounter.snapshot();
            Nd4j.exec(op);
            HostReadCounter.Snapshot delta = HostReadCounter.snapshot().since(before);
            if (isCuda()) {
                assertEquals(0, delta.getReads(),
                        "batched_gemm must consume device-written alpha/beta (" + scalarType
                                + ") on the device, without a device-to-host transfer: " + delta);
            }

            for (int i = 0; i < BS; i++) {
                float[][] a = as.get(i);
                float[][] b = bs.get(i);
                for (int r = 0; r < M; r++) {
                    for (int c = 0; c < N; c++) {
                        double dot = 0;
                        for (int k = 0; k < K; k++) {
                            dot += (double) a[r][k] * b[k][c];
                        }
                        double expected = alpha * dot;
                        assertEquals(expected, cArr[i].getDouble(r, c), 1e-4,
                                scalarType + " alpha/beta, batch " + i + ", element (" + r + "," + c + ")");
                    }
                }
            }
        } finally {
            for (INDArray a : arrays) {
                a.close();
            }
        }
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @Timeout(120)
    public void testDeviceWrittenFloatAlphaBeta(Nd4jBackend backend) {
        runAndCheck(DataType.FLOAT);
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @Timeout(120)
    public void testDeviceWrittenDoubleAlphaBetaWithFloatMatrices(Nd4jBackend backend) {
        runAndCheck(DataType.DOUBLE);
    }
}
