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

package org.eclipse.deeplearning4j.nd4j.autodiff.opvalidation;

import lombok.extern.slf4j.Slf4j;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.common.tests.tags.NativeTag;
import org.nd4j.common.tests.tags.TagNames;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.api.ops.impl.transforms.custom.MoeWeightedSum;
import org.nd4j.linalg.factory.Environment;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.factory.Nd4jBackend;
import org.nd4j.linalg.indexing.NDArrayIndex;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Correctness tests for moe_weighted_sum.
 *
 * Reference computation:
 *   out[t, d] = Σ_k  weights[t, k] * expertOutputs[t, k, d]
 *
 * Run command (CPU):
 *   cd /home/agibsonccc/Documents/GitHub/deeplearning4j/platform-tests && \
 *   /home/agibsonccc/dev-apps/mvn/bin/mvn test \
 *     -Dtest=TestMoeWeightedSum#* 2>&1 | tee /tmp/test-moe-weighted-sum.log
 *
 * Run command (CUDA):
 *   cd /home/agibsonccc/Documents/GitHub/deeplearning4j/platform-tests && \
 *   /home/agibsonccc/dev-apps/mvn/bin/mvn test \
 *     -Dbackend.artifactId=nd4j-cuda-12.9 \
 *     -Dtest=TestMoeWeightedSum#* 2>&1 | tee /tmp/test-moe-weighted-sum-cuda.log
 */
@Slf4j
@NativeTag
@Tag(TagNames.SAMEDIFF)
@DisplayName("MoeWeightedSum Op Tests")
public class TestMoeWeightedSum extends BaseOpValidation {

    @Override
    public long getTimeoutMilliseconds() {
        return 90000L;
    }

    // ──────────────────────────────────────────────────────────────────────────
    // Helper: compute reference output via plain loops (fp32 accumulation)
    // ──────────────────────────────────────────────────────────────────────────

    /**
     * Reference dense: expertOutputs [T, topK, D], weights [T, topK] → out [T, D]
     * Uses fp32 accumulation, stores in fp32.
     */
    private static float[] referenceDense(float[] eo, float[] w, int T, int topK, int D) {
        float[] out = new float[T * D];
        for (int t = 0; t < T; t++) {
            for (int k = 0; k < topK; k++) {
                float wk = w[t * topK + k];
                for (int d = 0; d < D; d++) {
                    out[t * D + d] += wk * eo[t * topK * D + k * D + d];
                }
            }
        }
        return out;
    }

    /**
     * Reference flat: eo [totalRows, D], w [T, topK], rowIndex [totalRows, 2] → out [T, D]
     */
    private static float[] referenceFlat(float[] eo, float[] w, int[] rowIndex,
                                          int totalRows, int T, int topK, int D) {
        float[] out = new float[T * D];
        for (int r = 0; r < totalRows; r++) {
            int tokenIdx = rowIndex[r * 2];
            int kIdx     = rowIndex[r * 2 + 1];
            float wk = w[tokenIdx * topK + kIdx];
            for (int d = 0; d < D; d++) {
                out[tokenIdx * D + d] += wk * eo[r * D + d];
            }
        }
        return out;
    }

    // ──────────────────────────────────────────────────────────────────────────
    // Dense mode (mode=0) tests
    // ──────────────────────────────────────────────────────────────────────────

    /**
     * Parameterized over (T, topK, D) combinations.
     *
     * Run: -Dtest=TestMoeWeightedSum#testDenseCorrectness*
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("MoeWeightedSum Dense - correctness sweep T x topK x D")
    public void testDenseCorrectness(Nd4jBackend backend) {
        int[]  Tvals    = {1, 7, 128};
        int[]  topKvals = {1, 2, 4, 6, 8};
        int[]  Dvals    = {16, 512};

        for (int T : Tvals) {
            for (int topK : topKvals) {
                for (int D : Dvals) {
                    Nd4j.getRandom().setSeed(12345L + T + topK * 100 + D);

                    INDArray eo = Nd4j.rand(DataType.FLOAT, T, topK, D);
                    INDArray w  = Nd4j.rand(DataType.FLOAT, T, topK);

                    // Normalise weights so each token sums to 1
                    INDArray wSum = w.sum(true, 1);
                    w = w.div(wSum);

                    // Run op
                    MoeWeightedSum op = new MoeWeightedSum(eo, w);
                    INDArray[] outs = Nd4j.exec(op);
                    INDArray result = outs[0];

                    // Verify shape
                    assertArrayEquals(new long[]{T, D}, result.shape(),
                        "Shape mismatch for T=" + T + " topK=" + topK + " D=" + D);

                    // Reference
                    float[] eoF = eo.toFloatVector();
                    float[] wF  = w.toFloatVector();
                    float[] ref = referenceDense(eoF, wF, T, topK, D);
                    float[] got = result.toFloatVector();

                    for (int i = 0; i < T * D; i++) {
                        assertEquals(ref[i], got[i], 1e-4f,
                            String.format("Mismatch at T=%d topK=%d D=%d idx=%d ref=%f got=%f",
                                T, topK, D, i, ref[i], got[i]));
                    }
                }
            }
        }
    }

    // ──────────────────────────────────────────────────────────────────────────
    // Dense mode — fp16 output
    // ──────────────────────────────────────────────────────────────────────────

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("MoeWeightedSum Dense - fp16 input/output")
    public void testDenseFp16(Nd4jBackend backend) {
        final int T = 32, topK = 4, D = 64;
        Nd4j.getRandom().setSeed(9999L);

        INDArray eoFp32 = Nd4j.rand(DataType.FLOAT, T, topK, D);
        INDArray wFp32  = Nd4j.rand(DataType.FLOAT, T, topK);
        // normalise
        wFp32 = wFp32.div(wFp32.sum(true, 1));

        // fp32 reference
        MoeWeightedSum opFp32 = new MoeWeightedSum(eoFp32, wFp32);
        INDArray refOut = Nd4j.exec(opFp32)[0];

        // fp16
        INDArray eoFp16 = eoFp32.castTo(DataType.HALF);
        INDArray wFp16  = wFp32.castTo(DataType.HALF);
        MoeWeightedSum opFp16 = new MoeWeightedSum(eoFp16, wFp16);
        INDArray fp16Out = Nd4j.exec(opFp16)[0];

        assertEquals(DataType.HALF, fp16Out.dataType(), "Output dataType must be HALF for HALF input");
        assertArrayEquals(new long[]{T, D}, fp16Out.shape());

        INDArray fp16OutFp32 = fp16Out.castTo(DataType.FLOAT);
        float[] ref = refOut.toFloatVector();
        float[] got = fp16OutFp32.toFloatVector();

        for (int i = 0; i < T * D; i++) {
            // fp16 accumulation error: allow up to 2e-2 relative
            float absErr = Math.abs(ref[i] - got[i]);
            float relTol = Math.max(2e-2f * Math.abs(ref[i]), 5e-3f);
            assertTrue(absErr <= relTol,
                String.format("fp16 mismatch at idx=%d ref=%f got=%f absErr=%f relTol=%f",
                    i, ref[i], got[i], absErr, relTol));
        }
    }

    // ──────────────────────────────────────────────────────────────────────────
    // Flat mode (mode=1) tests
    // ──────────────────────────────────────────────────────────────────────────

    /**
     * Verify flat mode matches dense mode when all tokens have the same topK.
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("MoeWeightedSum Flat - correctness vs dense reference")
    public void testFlatCorrectness(Nd4jBackend backend) {
        int[] Tvals    = {1, 7, 128};
        int[] topKvals = {1, 2, 4, 8};
        int[] Dvals    = {16, 512};

        for (int T : Tvals) {
            for (int topK : topKvals) {
                for (int D : Dvals) {
                    Nd4j.getRandom().setSeed(55555L + T + topK * 100 + D);

                    // Build dense expertOutputs and weights
                    INDArray eoDense = Nd4j.rand(DataType.FLOAT, T, topK, D);
                    INDArray w       = Nd4j.rand(DataType.FLOAT, T, topK);
                    w = w.div(w.sum(true, 1));

                    // Build flat [totalRows, D] = reshape(eoDense, [T*topK, D])
                    int totalRows = T * topK;
                    INDArray eoFlat = eoDense.reshape(totalRows, D);

                    // Build rowIndex [totalRows, 2]: row r maps to (r/topK, r%topK)
                    int[] riData = new int[totalRows * 2];
                    for (int r = 0; r < totalRows; r++) {
                        riData[r * 2]     = r / topK;   // token_idx
                        riData[r * 2 + 1] = r % topK;   // k_idx
                    }
                    INDArray rowIndex = Nd4j.createFromArray(riData).reshape(totalRows, 2);

                    // Flat op
                    MoeWeightedSum flatOp = new MoeWeightedSum(eoFlat, w, rowIndex);
                    INDArray flatResult   = Nd4j.exec(flatOp)[0];

                    // Dense op (reference)
                    MoeWeightedSum denseOp = new MoeWeightedSum(eoDense, w);
                    INDArray denseResult   = Nd4j.exec(denseOp)[0];

                    assertArrayEquals(new long[]{T, D}, flatResult.shape(),
                        "Shape mismatch flat T=" + T + " topK=" + topK + " D=" + D);

                    float[] flatF  = flatResult.toFloatVector();
                    float[] denseF = denseResult.toFloatVector();

                    for (int i = 0; i < T * D; i++) {
                        assertEquals(denseF[i], flatF[i], 1e-4f,
                            String.format("Flat vs Dense mismatch T=%d topK=%d D=%d idx=%d dense=%f flat=%f",
                                T, topK, D, i, denseF[i], flatF[i]));
                    }
                }
            }
        }
    }

    /**
     * Flat mode with INT64 rowIndex.
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("MoeWeightedSum Flat - INT64 rowIndex")
    public void testFlatInt64RowIndex(Nd4jBackend backend) {
        final int T = 8, topK = 2, D = 32;
        Nd4j.getRandom().setSeed(77777L);

        INDArray eoDense = Nd4j.rand(DataType.FLOAT, T, topK, D);
        INDArray w       = Nd4j.rand(DataType.FLOAT, T, topK);
        w = w.div(w.sum(true, 1));

        int totalRows = T * topK;
        INDArray eoFlat = eoDense.reshape(totalRows, D);

        // INT64 rowIndex
        long[] riData = new long[totalRows * 2];
        for (int r = 0; r < totalRows; r++) {
            riData[r * 2]     = r / topK;
            riData[r * 2 + 1] = r % topK;
        }
        INDArray rowIndex64 = Nd4j.createFromArray(riData).reshape(totalRows, 2);
        assertEquals(DataType.INT64, rowIndex64.dataType());

        MoeWeightedSum flatOp  = new MoeWeightedSum(eoFlat, w, rowIndex64);
        INDArray flatResult    = Nd4j.exec(flatOp)[0];

        // Dense reference
        MoeWeightedSum denseOp = new MoeWeightedSum(eoDense, w);
        INDArray denseResult   = Nd4j.exec(denseOp)[0];

        assertArrayEquals(new long[]{T, D}, flatResult.shape());
        float[] flatF  = flatResult.toFloatVector();
        float[] denseF = denseResult.toFloatVector();
        for (int i = 0; i < T * D; i++) {
            assertEquals(denseF[i], flatF[i], 1e-4f,
                "INT64 rowIndex mismatch at idx=" + i);
        }
    }

    // ──────────────────────────────────────────────────────────────────────────
    // CPU / CUDA parity: compare outputs for same inputs
    // (relies on running both backends in the parameterised suite)
    // ──────────────────────────────────────────────────────────────────────────

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("MoeWeightedSum - matches pure SameDiff mul+sum reference")
    public void testMatchesPureComposition(Nd4jBackend backend) {
        // Verify against a SameDiff mul + sum construction (the "obvious" formulation)
        final int T = 16, topK = 4, D = 64;
        Nd4j.getRandom().setSeed(42L);

        INDArray eoArr = Nd4j.rand(DataType.FLOAT, T, topK, D);
        INDArray wArr  = Nd4j.rand(DataType.FLOAT, T, topK);
        wArr = wArr.div(wArr.sum(true, 1));

        // Reference: wArr expanded [T, topK, 1] * eoArr [T, topK, D] → sum over dim 1 → [T, D]
        INDArray wExpanded = wArr.reshape(T, topK, 1);          // [T, topK, 1] broadcast
        INDArray refOut    = eoArr.mul(wExpanded).sum(1);        // [T, D]

        // Op
        MoeWeightedSum op = new MoeWeightedSum(eoArr, wArr);
        INDArray opOut = Nd4j.exec(op)[0];

        assertArrayEquals(new long[]{T, D}, opOut.shape());
        float[] ref = refOut.toFloatVector();
        float[] got = opOut.toFloatVector();
        for (int i = 0; i < T * D; i++) {
            assertEquals(ref[i], got[i], 2e-5f,
                "mul+sum mismatch at idx=" + i + " ref=" + ref[i] + " got=" + got[i]);
        }
    }

    // ──────────────────────────────────────────────────────────────────────────
    // Validation error cases
    // ──────────────────────────────────────────────────────────────────────────

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("MoeWeightedSum Dense - rank validation errors")
    public void testDenseValidationErrors(Nd4jBackend backend) {
        // rank-2 expertOutputs should fail in dense mode
        INDArray badEo = Nd4j.rand(DataType.FLOAT, 4, 8);  // should be [T, topK, D]
        INDArray w     = Nd4j.rand(DataType.FLOAT, 4, 2);
        MoeWeightedSum op = new MoeWeightedSum(badEo, w);
        assertThrows(Exception.class, () -> Nd4j.exec(op),
            "Dense mode with rank-2 expertOutputs must throw");
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("MoeWeightedSum Flat - rank validation errors")
    public void testFlatValidationErrors(Nd4jBackend backend) {
        // rank-3 expertOutputs should fail in flat mode (requires rank 2)
        INDArray badEo    = Nd4j.rand(DataType.FLOAT, 4, 2, 8);
        INDArray w        = Nd4j.rand(DataType.FLOAT, 4, 2);
        INDArray rowIndex = Nd4j.createFromArray(new int[]{0,0, 0,1, 1,0, 1,1}).reshape(4, 2);
        MoeWeightedSum op = new MoeWeightedSum(badEo, w, rowIndex);
        assertThrows(Exception.class, () -> Nd4j.exec(op),
            "Flat mode with rank-3 expertOutputs must throw");
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("MoeWeightedSum Dense - T mismatch validation error")
    public void testDenseTMismatch(Nd4jBackend backend) {
        // expertOutputs T=4, weights T=5 — must fail
        INDArray eo = Nd4j.rand(DataType.FLOAT, 4, 2, 8);
        INDArray w  = Nd4j.rand(DataType.FLOAT, 5, 2);  // T mismatch
        MoeWeightedSum op = new MoeWeightedSum(eo, w);
        assertThrows(Exception.class, () -> Nd4j.exec(op),
            "T mismatch must throw");
    }

    // ──────────────────────────────────────────────────────────────────────────
    // Edge case: topK = 1 (single expert, no summation needed)
    // ──────────────────────────────────────────────────────────────────────────

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("MoeWeightedSum Dense - topK=1")
    public void testTopK1(Nd4jBackend backend) {
        final int T = 32, D = 128;
        Nd4j.getRandom().setSeed(1111L);

        INDArray eo = Nd4j.rand(DataType.FLOAT, T, 1, D);
        INDArray w  = Nd4j.ones(DataType.FLOAT, T, 1);  // all weights = 1.0

        MoeWeightedSum op = new MoeWeightedSum(eo, w);
        INDArray result   = Nd4j.exec(op)[0];

        assertArrayEquals(new long[]{T, D}, result.shape());

        // With topK=1 and weight=1.0, output must equal expertOutputs squeezed on dim 1
        INDArray expected = eo.reshape(T, D);
        float[] expF = expected.toFloatVector();
        float[] gotF = result.toFloatVector();
        for (int i = 0; i < T * D; i++) {
            assertEquals(expF[i], gotF[i], 1e-5f,
                "topK=1 mismatch at idx=" + i);
        }
    }

    // ──────────────────────────────────────────────────────────────────────────
    // Large-batch smoke test (T=128, topK=8, D=512)
    // ──────────────────────────────────────────────────────────────────────────

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("MoeWeightedSum Dense - large batch smoke test T=128 topK=8 D=512")
    public void testLargeBatchSmoke(Nd4jBackend backend) {
        final int T = 128, topK = 8, D = 512;
        Nd4j.getRandom().setSeed(2024L);

        INDArray eo = Nd4j.rand(DataType.FLOAT, T, topK, D);
        INDArray w  = Nd4j.rand(DataType.FLOAT, T, topK);
        w = w.div(w.sum(true, 1));

        MoeWeightedSum op = new MoeWeightedSum(eo, w);
        INDArray result   = Nd4j.exec(op)[0];

        assertArrayEquals(new long[]{T, D}, result.shape());

        // Spot-check a handful of elements
        float[] eoF  = eo.toFloatVector();
        float[] wF   = w.toFloatVector();
        float[] ref  = referenceDense(eoF, wF, T, topK, D);
        float[] got  = result.toFloatVector();

        // Check every 100th element for speed
        for (int i = 0; i < T * D; i += 100) {
            assertEquals(ref[i], got[i], 1e-3f,
                "Large smoke mismatch at idx=" + i);
        }
    }

    // ──────────────────────────────────────────────────────────────────────────
    // Flat mode — a row whose {token, k} lies outside [0, T) x [0, topK) contributes nothing
    // ──────────────────────────────────────────────────────────────────────────

    /**
     * Reference flat accumulation that skips every row whose {token, k} entry is out of range, as both
     * backends do (the accumulate-by-index contract of ADR 0128).
     */
    private static float[] referenceFlatSkippingInvalidRows(float[] eo, float[] w, int[] rowIndex,
                                                            int totalRows, int T, int topK, int D) {
        float[] out = new float[T * D];
        for (int r = 0; r < totalRows; r++) {
            int tokenIdx = rowIndex[r * 2];
            int kIdx     = rowIndex[r * 2 + 1];
            if (tokenIdx < 0 || tokenIdx >= T || kIdx < 0 || kIdx >= topK) {
                continue;
            }
            float wk = w[tokenIdx * topK + kIdx];
            for (int d = 0; d < D; d++) {
                out[tokenIdx * D + d] += wk * eo[r * D + d];
            }
        }
        return out;
    }

    /**
     * Negative padding and too large token / k entries (a corrupt route table) read no weight and write no
     * output row: the result equals the accumulation over the valid rows alone, for INT32 and INT64 tables.
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("MoeWeightedSum Flat - out-of-range rowIndex entries contribute nothing")
    public void testFlatOutOfRangeRowsAreSkipped(Nd4jBackend backend) {
        final int T = 4, topK = 2, D = 8;
        Nd4j.getRandom().setSeed(31415L);

        // 8 valid rows, then 6 invalid ones: token < 0, token == T, k < 0, k == topK, both negative, both too large
        int[] riData = new int[]{
            0, 0,  0, 1,  1, 0,  1, 1,  2, 0,  2, 1,  3, 0,  3, 1,
            -1, 0,  T, 0,  0, -1,  0, topK,  -1, -1,  T + 5, topK + 5};
        final int totalRows = riData.length / 2;
        final int validRows = T * topK;
        assertEquals(validRows + 6, totalRows);

        INDArray eoFlat = Nd4j.rand(DataType.FLOAT, totalRows, D);
        // An invalid row that leaked into the sum would show as a huge value.
        for (int r = validRows; r < totalRows; r++) {
            eoFlat.getRow(r).assign(1.0e30f);
        }
        INDArray w = Nd4j.rand(DataType.FLOAT, T, topK);

        float[] ref = referenceFlatSkippingInvalidRows(eoFlat.toFloatVector(), w.toFloatVector(), riData,
            totalRows, T, topK, D);

        for (DataType indexType : new DataType[]{DataType.INT32, DataType.INT64}) {
            INDArray rowIndex = Nd4j.createFromArray(riData).reshape(totalRows, 2).castTo(indexType);
            INDArray result = Nd4j.exec(new MoeWeightedSum(eoFlat, w, rowIndex))[0];

            assertArrayEquals(new long[]{T, D}, result.shape(), "shape with " + indexType + " rowIndex");
            float[] got = result.toFloatVector();
            for (int i = 0; i < T * D; i++) {
                assertEquals(ref[i], got[i], 1e-5f,
                    "out-of-range rows must contribute nothing: idx=" + i + " " + indexType + " rowIndex");
            }
        }
    }

    // ──────────────────────────────────────────────────────────────────────────
    // Non-FLOAT expertOutputs, weights stored at another floating type (dense and flat)
    // ──────────────────────────────────────────────────────────────────────────

    /**
     * Runs the dense and the flat layouts with expertOutputs of eoType and weights of wType on the values both
     * operands really hold. The result takes expertOutputs' type and rounds the accumulation once.
     */
    private static void checkMixedTypes(DataType eoType, DataType wType) {
        final int T = 5, topK = 3, D = 24;
        Nd4j.getRandom().setSeed(2718L);

        INDArray eoDense = Nd4j.rand(DataType.FLOAT, T, topK, D).castTo(eoType);
        INDArray w       = Nd4j.rand(DataType.FLOAT, T, topK).castTo(wType);
        double[] eoD = eoDense.castTo(DataType.DOUBLE).toDoubleVector();
        double[] wD  = w.castTo(DataType.DOUBLE).toDoubleVector();

        final int totalRows = T * topK;
        int[] riData = new int[totalRows * 2];
        for (int r = 0; r < totalRows; r++) {
            riData[r * 2]     = r / topK;
            riData[r * 2 + 1] = r % topK;
        }
        INDArray rowIndex = Nd4j.createFromArray(riData).reshape(totalRows, 2);
        INDArray eoFlat   = eoDense.reshape(totalRows, D);

        String what = "expertOutputs " + eoType + ", weights " + wType;
        INDArray dense = Nd4j.exec(new MoeWeightedSum(eoDense, w))[0];
        INDArray flat  = Nd4j.exec(new MoeWeightedSum(eoFlat, w, rowIndex))[0];
        INDArray[] results = {dense, flat};
        String[] layouts = {"dense", "flat"};

        for (int layout = 0; layout < results.length; layout++) {
            INDArray out = results[layout];
            assertEquals(eoType, out.dataType(), "the " + layouts[layout] + " result takes expertOutputs' type: " + what);
            assertArrayEquals(new long[]{T, D}, out.shape(), layouts[layout] + " shape: " + what);

            double[] got = out.castTo(DataType.DOUBLE).toDoubleVector();
            for (int t = 0; t < T; t++) {
                for (int d = 0; d < D; d++) {
                    double ref = 0.0;
                    for (int k = 0; k < topK; k++) {
                        ref += wD[t * topK + k] * eoD[(t * topK + k) * D + d];
                    }
                    // One rounding into the output type (half of its ulp) on top of the AccT accumulation.
                    double tol;
                    if (eoType == DataType.DOUBLE) {
                        tol = 1e-12;
                    } else if (eoType == DataType.HALF) {
                        tol = 2e-3 * Math.abs(ref) + 1e-3;
                    } else {
                        tol = 8e-3 * Math.abs(ref) + 1e-3;
                    }
                    assertEquals(ref, got[t * D + d], tol,
                        layouts[layout] + " mismatch at t=" + t + " d=" + d + ": " + what);
                }
            }
        }
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("MoeWeightedSum - DOUBLE/HALF/BFLOAT16 expertOutputs with weights of another floating type")
    public void testNonFloatExpertOutputsWithMixedWeightTypes(Nd4jBackend backend) {
        DataType[] eoTypes = {DataType.DOUBLE, DataType.HALF, DataType.BFLOAT16};
        DataType[] wTypes  = {DataType.FLOAT, DataType.DOUBLE, DataType.HALF};
        for (DataType eoType : eoTypes) {
            for (DataType wType : wTypes) {
                checkMixedTypes(eoType, wType);
            }
        }
    }

    // ──────────────────────────────────────────────────────────────────────────
    // Dense 2D column-tiling + 128-bit vectorization parity (all float types,
    // aligned/unaligned, F-order, stepped views, caller-provided outputs)
    // ──────────────────────────────────────────────────────────────────────────

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("MoeWeightedSum Dense - bit-exact parity across 2D column-tiled, vectorized, unaligned, and F-order layouts")
    public void testDenseColumnTiledAndVectorizedParity(Nd4jBackend backend) {
        DataType[] dtypes = {DataType.BFLOAT16, DataType.HALF, DataType.FLOAT, DataType.DOUBLE};
        int[] tVals = {1, 3, 8, 16};
        int[] topKVals = {2, 8};
        int[] dVals = {1024, 1536, 2048, 4096, 1025, 2050};

        for (DataType dt : dtypes) {
            DataType wType = (dt == DataType.DOUBLE) ? DataType.DOUBLE : DataType.FLOAT;
            for (int T : tVals) {
                for (int topK : topKVals) {
                    for (int D : dVals) {
                        Nd4j.getRandom().setSeed(88001L + dt.ordinal() * 1000L + T * 37L + topK * 13L + D);
                        INDArray eo = Nd4j.rand(DataType.FLOAT, T, topK, D).subi(0.5f).castTo(dt);
                        INDArray w = Nd4j.rand(DataType.FLOAT, T, topK);
                        w = w.div(w.sum(true, 1)).castTo(wType);

                        // 1. Contiguous C-order (exercises 2D col-tiling + 128-bit vectorized path when aligned)
                        INDArray outContig = Nd4j.create(dt, T, D);
                        DynamicCustomOp opContig = DynamicCustomOp.builder("moe_weighted_sum")
                            .addInputs(eo, w)
                            .addOutputs(outContig)
                            .addIntegerArguments(0)
                            .build();
                        Nd4j.exec(opContig);

                        // 2. 1-element-shifted unaligned view with identical values (forces scalar fallback on GPU)
                        INDArray eoPadded = Nd4j.zeros(dt, T, topK, D + 8);
                        INDArray eoUnaligned = eoPadded.get(
                            NDArrayIndex.all(), NDArrayIndex.all(), NDArrayIndex.interval(1, D + 1));
                        eoUnaligned.assign(eo);

                        INDArray outPadded = Nd4j.zeros(dt, T, D + 8);
                        INDArray outUnaligned = outPadded.get(
                            NDArrayIndex.all(), NDArrayIndex.interval(1, D + 1));
                        DynamicCustomOp opUnaligned = DynamicCustomOp.builder("moe_weighted_sum")
                            .addInputs(eoUnaligned, w)
                            .addOutputs(outUnaligned)
                            .addIntegerArguments(0)
                            .build();
                        Nd4j.exec(opUnaligned);

                        // Contiguous vectorized/tiled output MUST be bit-identical to unaligned scalar output
                        if (dt == DataType.DOUBLE) {
                            double[] c = outContig.toDoubleVector();
                            double[] u = outUnaligned.dup('c').toDoubleVector();
                            for (int i = 0; i < c.length; i++) {
                                assertEquals(Double.doubleToRawLongBits(u[i]), Double.doubleToRawLongBits(c[i]),
                                    String.format("Bit mismatch DOUBLE T=%d topK=%d D=%d idx=%d scalar=%g vec=%g",
                                        T, topK, D, i, u[i], c[i]));
                            }
                        } else {
                            float[] c = outContig.castTo(DataType.FLOAT).toFloatVector();
                            float[] u = outUnaligned.dup('c').castTo(DataType.FLOAT).toFloatVector();
                            for (int i = 0; i < c.length; i++) {
                                assertEquals(Float.floatToRawIntBits(u[i]), Float.floatToRawIntBits(c[i]),
                                    String.format("Bit mismatch %s T=%d topK=%d D=%d idx=%d scalar=%g vec=%g",
                                        dt, T, topK, D, i, u[i], c[i]));
                            }
                        }

                        // 3. Independent host reference check on representative slices
                        if (T <= 3 && (D == 1024 || D == 2048 || D == 1025)) {
                            double[] eoD = eo.castTo(DataType.DOUBLE).toDoubleVector();
                            double[] wD = w.castTo(DataType.DOUBLE).toDoubleVector();
                            double[] gotD = outContig.castTo(DataType.DOUBLE).toDoubleVector();
                            double tol = (dt == DataType.DOUBLE) ? 1e-12
                                : (dt == DataType.FLOAT) ? 1e-5
                                : (dt == DataType.HALF) ? 2e-3
                                : 8e-3;
                            for (int t = 0; t < T; t++) {
                                for (int d = 0; d < D; d++) {
                                    double ref = 0.0;
                                    for (int k = 0; k < topK; k++) {
                                        ref += wD[t * topK + k] * eoD[(t * topK + k) * D + d];
                                    }
                                    double allowed = tol * Math.max(1.0, Math.abs(ref));
                                    assertEquals(ref, gotD[t * D + d], allowed,
                                        String.format("Host ref mismatch %s T=%d topK=%d D=%d t=%d d=%d",
                                            dt, T, topK, D, t, d));
                                }
                            }
                        }
                    }
                }
            }

            // 4. F-order and stepped views (strideD != 1)
            final int T = 3, topK = 8, D = 2048;
            Nd4j.getRandom().setSeed(99001L + dt.ordinal());
            INDArray eoC = Nd4j.rand(DataType.FLOAT, T, topK, D).subi(0.5f).castTo(dt);
            INDArray eoF = eoC.dup('f');
            INDArray wC = Nd4j.rand(DataType.FLOAT, T, topK);
            wC = wC.div(wC.sum(true, 1)).castTo(wType);

            INDArray refC = Nd4j.exec(new MoeWeightedSum(eoC, wC))[0];
            INDArray outF = Nd4j.create(dt, new long[]{T, D}, 'f');
            DynamicCustomOp opF = DynamicCustomOp.builder("moe_weighted_sum")
                .addInputs(eoF, wC)
                .addOutputs(outF)
                .addIntegerArguments(0)
                .build();
            Nd4j.exec(opF);

            INDArray eoWide = Nd4j.zeros(dt, T, topK, D * 2);
            INDArray eoStepped = eoWide.get(
                NDArrayIndex.all(), NDArrayIndex.all(), NDArrayIndex.interval(0, 2, D * 2));
            eoStepped.assign(eoC);
            INDArray outStepped = Nd4j.exec(new MoeWeightedSum(eoStepped, wC))[0];

            double[] rArr = refC.castTo(DataType.DOUBLE).toDoubleVector();
            double[] fArr = outF.dup('c').castTo(DataType.DOUBLE).toDoubleVector();
            double[] sArr = outStepped.castTo(DataType.DOUBLE).toDoubleVector();
            for (int i = 0; i < rArr.length; i++) {
                assertEquals(Double.doubleToRawLongBits(rArr[i]), Double.doubleToRawLongBits(fArr[i]),
                    "F-order bit mismatch for " + dt + " idx=" + i);
                assertEquals(Double.doubleToRawLongBits(rArr[i]), Double.doubleToRawLongBits(sArr[i]),
                    "Stepped view bit mismatch for " + dt + " idx=" + i);
            }
        }
    }

    // ──────────────────────────────────────────────────────────────────────────
    // Decode microbenchmark:
    //   1) DSP CUDA-Graph replay of 64 native moe_weighted_sum ops (isolates
    //      pure GPU kernel latency at decode T in {1, 3, 8} without JNI overhead)
    //   2) Eager sustained bandwidth sweep (T in {64, 256, 512})
    // ──────────────────────────────────────────────────────────────────────────

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("MoeWeightedSum Dense - decode latency and bandwidth microbenchmark")
    public void testDenseDecodeMicrobenchmark(Nd4jBackend backend) {
        final int topK = 8;
        final int trials = 5;

        // Global upfront JIT + GPU clock warmup so the first timed shape is not cold
        {
            INDArray warmEo = Nd4j.rand(DataType.FLOAT, 8, topK, 2048).castTo(DataType.BFLOAT16);
            INDArray warmW = Nd4j.ones(DataType.FLOAT, 8, topK).divi(topK);
            INDArray warmOut = Nd4j.create(DataType.BFLOAT16, 8, 2048);
            DynamicCustomOp warmOp = DynamicCustomOp.builder("moe_weighted_sum")
                .addInputs(warmEo, warmW)
                .addOutputs(warmOut)
                .addIntegerArguments(0)
                .build();
            for (int i = 0; i < 300; i++) {
                Nd4j.exec(warmOp);
            }
            Nd4j.getExecutioner().commit();
        }

        // Part 1: CUDA Graph Replay of 64 native moe_weighted_sum ops (T in {1, 3, 8})
        final String backendName = backend != null ? backend.getClass().getSimpleName().toLowerCase() : "";
        final boolean isCuda = backendName.contains("cuda") || backendName.contains("cublas");
        if (isCuda) {
            final int graphOps = 128;
            final int graphWarmup = 10;   // enough executions to reach DSP REPLAYING
            final int graphIters = 50;    // 6,400 kernel launches per trial
            DataType[] graphDtypes = {DataType.BFLOAT16, DataType.HALF, DataType.FLOAT};
            int[][] graphShapes = {
                {1, 2048}, {3, 2048}, {8, 2048},
                {1, 4096}, {3, 4096}, {8, 4096},
                {1, 7168}, {3, 7168}, {8, 7168}
            };

            Environment env = Nd4j.getEnvironment();
            boolean prevSkipTriton = env.tritonSkipKernels();
            env.setTritonSkipKernels(true);
            try {
                for (DataType dt : graphDtypes) {
                    final long elemBytes = dt.width();
                    for (int[] shape : graphShapes) {
                        final int T = shape[0];
                        final int D = shape[1];
                        Nd4j.getRandom().setSeed(5150L + dt.ordinal() * 100L + T * 10L + D);

                        SameDiff sd = SameDiff.create();
                        sd.setDspAutoCompileEnabled(true);
                        sd.setDspNativeAutoCompileEnabled(true);

                        SDVariable[] eoVars = new SDVariable[4];
                        Map<String, INDArray> feeds = new LinkedHashMap<>();
                        for (int b = 0; b < 4; b++) {
                            String name = "eo_" + b;
                            eoVars[b] = sd.placeHolder(name, dt, T, topK, D);
                            feeds.put(name, Nd4j.rand(DataType.FLOAT, T, topK, D).subi(0.5f).castTo(dt));
                        }
                        SDVariable wVar = sd.placeHolder("w", DataType.FLOAT, T, topK);
                        INDArray wArr = Nd4j.rand(DataType.FLOAT, T, topK);
                        wArr = wArr.div(wArr.sum(true, 1));
                        feeds.put("w", wArr);

                        SDVariable[] opOuts = new SDVariable[graphOps];
                        for (int opIdx = 0; opIdx < graphOps; opIdx++) {
                            MoeWeightedSum mws = new MoeWeightedSum(sd, eoVars[opIdx & 3], wVar);
                            opOuts[opIdx] = mws.outputVariable();
                        }
                        // Single variadic mergeAdd keeps all 128 ops live while copying only 1 output tensor
                        SDVariable merged = sd.math().mergeAdd("merged_out", opOuts);
                        List<String> outNames = List.of(merged.name());

                        Map<String, INDArray> lastRes = null;
                        for (int i = 0; i < graphWarmup; i++) {
                            lastRes = sd.output(feeds, outNames);
                        }
                        Nd4j.getExecutioner().commit();

                        double[] trialUs = new double[trials];
                        for (int tr = 0; tr < trials; tr++) {
                            long t0 = System.nanoTime();
                            for (int i = 0; i < graphIters; i++) {
                                lastRes = sd.output(feeds, outNames);
                            }
                            Nd4j.getExecutioner().commit();
                            long t1 = System.nanoTime();
                            trialUs[tr] = (t1 - t0) / (1000.0 * graphIters * graphOps);
                        }
                        Arrays.sort(trialUs);
                        double medianUs = trialUs[trials / 2];
                        double bytes = (double) T * topK * D * elemBytes + (double) T * topK * 4.0
                            + (double) T * D * elemBytes;
                        double effGBs = bytes / (medianUs * 1e3);

                        System.out.printf(
                            "MOE_GRAPH_BENCH dtype=%s T=%d topK=%d D=%d median_us_per_op=%.3f eff_GBs=%.2f%n",
                            dt, T, topK, D, medianUs, effGBs);

                        INDArray sampleOut = lastRes.get("merged_out");
                        double sumAbs = sampleOut.castTo(DataType.DOUBLE).norm1Number().doubleValue();
                        assertTrue(Double.isFinite(sumAbs) && sumAbs > 0.0,
                            "Graph bench output must be finite and non-zero");
                        sd.close();
                    }
                }
            } finally {
                env.setTritonSkipKernels(prevSkipTriton);
            }
        }

        // Part 2: Eager sustained DRAM bandwidth sweep (exceeds 72 MB L2 on RTX 4090)
        final int warmupIters = 20;
        final int benchIters = 50;
        DataType[] dtypes = {DataType.BFLOAT16, DataType.HALF, DataType.FLOAT};
        int[][] shapes = {
            {512, 4096}, {1024, 4096}, {2048, 4096}
        };

        for (DataType dt : dtypes) {
            final long elemBytes = dt.width();
            for (int[] shape : shapes) {
                final int T = shape[0];
                final int D = shape[1];
                Nd4j.getRandom().setSeed(4242L + dt.ordinal() * 100L + T * 10L + D);

                INDArray eo = Nd4j.rand(DataType.FLOAT, T, topK, D).subi(0.5f).castTo(dt);
                INDArray w = Nd4j.rand(DataType.FLOAT, T, topK);
                w = w.div(w.sum(true, 1));
                INDArray out = Nd4j.create(dt, T, D);

                DynamicCustomOp op = DynamicCustomOp.builder("moe_weighted_sum")
                    .addInputs(eo, w)
                    .addOutputs(out)
                    .addIntegerArguments(0)
                    .build();

                for (int i = 0; i < warmupIters; i++) {
                    Nd4j.exec(op);
                }
                Nd4j.getExecutioner().commit();

                double[] trialUs = new double[trials];
                for (int tr = 0; tr < trials; tr++) {
                    long t0 = System.nanoTime();
                    for (int i = 0; i < benchIters; i++) {
                        Nd4j.exec(op);
                    }
                    Nd4j.getExecutioner().commit();
                    long t1 = System.nanoTime();
                    trialUs[tr] = (t1 - t0) / (1000.0 * benchIters);
                }
                Arrays.sort(trialUs);
                double medianUs = trialUs[trials / 2];
                double bytes = (double) T * topK * D * elemBytes + (double) T * topK * 4.0
                    + (double) T * D * elemBytes;
                double effGBs = bytes / (medianUs * 1e3);

                System.out.printf("MOE_EAGER_BENCH dtype=%s T=%d topK=%d D=%d median_us=%.3f eff_GBs=%.2f%n",
                    dt, T, topK, D, medianUs, effGBs);

                double sumAbs = out.castTo(DataType.DOUBLE).norm1Number().doubleValue();
                assertTrue(Double.isFinite(sumAbs) && sumAbs > 0.0,
                    "Benchmark output must be finite and non-zero for " + dt + " T=" + T + " D=" + D);
            }
        }
    }
}
