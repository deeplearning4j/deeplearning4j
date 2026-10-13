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

package org.eclipse.deeplearning4j.nd4j.linalg.ops;

import lombok.extern.slf4j.Slf4j;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.EnumSource;
import org.nd4j.linalg.BaseNd4jTestWithBackends;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.api.ops.impl.scatter.ScatterNdAdd;
import org.nd4j.linalg.api.ops.impl.scatter.ScatterNdSub;
import org.nd4j.linalg.api.ops.impl.scatter.ScatterNdUpdate;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.indexing.NDArrayIndex;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Execution-level tests for the scatter_nd_update op.
 *
 * scatter_nd_update(ref, indices, updates) copies ref → output then overwrites
 * output at the positions given by indices with the values from updates.
 * These tests verify:
 *   1. Basic correctness (1-D, 2-D, 4-D)
 *   2. Non-scattered positions are preserved exactly
 *   3. Output is independent of whether the output buffer was pre-zeroed
 *   4. KV-cache-shaped tensors (the DSP hot path)
 *   5. Multiple data types (FLOAT, HALF, DOUBLE)
 *   6. Edge cases: single-element scatter, full-overwrite scatter
 *   7. Duplicate-index contract: scatter_nd / scatter_nd_add / scatter_nd_sub accumulate,
 *      scatter_nd_update keeps the last index; out-of-range rows skipped; view inputs
 */
@Slf4j
@DisplayName("scatter_nd_update op execution tests")
public class TestScatterNdUpdate extends BaseNd4jTestWithBackends {

    @Override
    public char ordering() {
        return 'c';
    }

    // ── 1-D basic correctness ───────────────────────────────────────────────

    @Test
    @DisplayName("1-D: scatter single index preserves non-scattered elements")
    public void test1dSingleIndex() {
        // ref = [10, 20, 30, 40, 50]
        INDArray ref = Nd4j.createFromArray(10.0f, 20.0f, 30.0f, 40.0f, 50.0f);
        // indices = [[2]] — update position 2
        INDArray indices = Nd4j.createFromArray(new int[][]{{2}});
        // updates = [99]
        INDArray updates = Nd4j.createFromArray(99.0f);

        INDArray result = Nd4j.exec(new ScatterNdUpdate(ref, indices, updates))[0];

        assertEquals(10.0f, result.getFloat(0), 1e-5, "position 0 should be preserved");
        assertEquals(20.0f, result.getFloat(1), 1e-5, "position 1 should be preserved");
        assertEquals(99.0f, result.getFloat(2), 1e-5, "position 2 should be updated");
        assertEquals(40.0f, result.getFloat(3), 1e-5, "position 3 should be preserved");
        assertEquals(50.0f, result.getFloat(4), 1e-5, "position 4 should be preserved");
    }

    @Test
    @DisplayName("1-D: scatter multiple indices")
    public void test1dMultipleIndices() {
        INDArray ref = Nd4j.createFromArray(1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f);
        // Update positions 0, 3, 5
        INDArray indices = Nd4j.createFromArray(new int[][]{{0}, {3}, {5}});
        INDArray updates = Nd4j.createFromArray(100.0f, 400.0f, 600.0f);

        INDArray result = Nd4j.exec(new ScatterNdUpdate(ref, indices, updates))[0];

        assertEquals(100.0f, result.getFloat(0), 1e-5);
        assertEquals(2.0f,   result.getFloat(1), 1e-5, "position 1 should be preserved");
        assertEquals(3.0f,   result.getFloat(2), 1e-5, "position 2 should be preserved");
        assertEquals(400.0f, result.getFloat(3), 1e-5);
        assertEquals(5.0f,   result.getFloat(4), 1e-5, "position 4 should be preserved");
        assertEquals(600.0f, result.getFloat(5), 1e-5);
    }

    // ── 2-D correctness ─────────────────────────────────────────────────────

    @Test
    @DisplayName("2-D: scatter row into matrix preserves other rows")
    public void test2dScatterRow() {
        // ref = [[1,2,3],[4,5,6],[7,8,9]]  shape [3,3]
        INDArray ref = Nd4j.createFromArray(new float[][]{
                {1, 2, 3},
                {4, 5, 6},
                {7, 8, 9}
        });
        // Scatter at row index 1
        INDArray indices = Nd4j.createFromArray(new int[][]{{1}});
        // updates = [[10, 20, 30]]  shape [1,3]
        INDArray updates = Nd4j.createFromArray(new float[][]{{10, 20, 30}});

        INDArray result = Nd4j.exec(new ScatterNdUpdate(ref, indices, updates))[0];

        // Row 0 and 2 preserved
        assertEquals(1.0f,  result.getFloat(0, 0), 1e-5, "row 0 col 0 preserved");
        assertEquals(2.0f,  result.getFloat(0, 1), 1e-5, "row 0 col 1 preserved");
        assertEquals(3.0f,  result.getFloat(0, 2), 1e-5, "row 0 col 2 preserved");
        // Row 1 updated
        assertEquals(10.0f, result.getFloat(1, 0), 1e-5, "row 1 col 0 updated");
        assertEquals(20.0f, result.getFloat(1, 1), 1e-5, "row 1 col 1 updated");
        assertEquals(30.0f, result.getFloat(1, 2), 1e-5, "row 1 col 2 updated");
        // Row 2 preserved
        assertEquals(7.0f,  result.getFloat(2, 0), 1e-5, "row 2 col 0 preserved");
        assertEquals(8.0f,  result.getFloat(2, 1), 1e-5, "row 2 col 1 preserved");
        assertEquals(9.0f,  result.getFloat(2, 2), 1e-5, "row 2 col 2 preserved");
    }

    // ── 4-D KV-cache-shaped tensor ──────────────────────────────────────────

    @Test
    @DisplayName("4-D KV cache: scatter single position preserves all other positions")
    public void test4dKvCacheScatter() {
        // Simulate KV cache: [batch=1, heads=4, seqLen=8, dim=16]
        int batch = 1, heads = 4, seqLen = 8, dim = 16;
        INDArray kvCache = Nd4j.linspace(DataType.FLOAT, 1.0, 1.0, batch * heads * seqLen * dim)
                .reshape(batch, heads, seqLen, dim);

        // Take a snapshot of the original for comparison
        INDArray originalCopy = kvCache.dup();

        // Scatter at position [0, :, 5, :] — update all heads at seqLen=5
        // indices shape: [1, 1] pointing to batch=0
        // For scatter_nd_update on 4-D, index [0] means "update all of kvCache[0, ...]"
        // Instead, let's scatter a specific [batch, head, pos] = [0, 0, 5]
        // indices = [[0, 0, 5]]  (3-D index into the 4-D ref)
        INDArray indices = Nd4j.createFromArray(new int[][]{{0, 0, 5}});
        // updates = shape [1, dim=16] — single slice
        INDArray updates = Nd4j.ones(DataType.FLOAT, 1, dim).mul(-999.0f);

        INDArray result = Nd4j.exec(new ScatterNdUpdate(kvCache, indices, updates))[0];

        // Verify the scattered position was updated
        for (int d = 0; d < dim; d++) {
            assertEquals(-999.0f, result.getFloat(0, 0, 5, d), 1e-5,
                    "position [0,0,5," + d + "] should be updated to -999");
        }

        // Verify ALL other positions are preserved from original
        int mismatchCount = 0;
        for (int b = 0; b < batch; b++) {
            for (int h = 0; h < heads; h++) {
                for (int s = 0; s < seqLen; s++) {
                    if (b == 0 && h == 0 && s == 5) continue; // skip scattered position
                    for (int d = 0; d < dim; d++) {
                        float expected = originalCopy.getFloat(b, h, s, d);
                        float actual = result.getFloat(b, h, s, d);
                        if (Math.abs(expected - actual) > 1e-5) {
                            mismatchCount++;
                            if (mismatchCount <= 3) {
                                log.error("Mismatch at [{},{},{},{}]: expected={} actual={}",
                                        b, h, s, d, expected, actual);
                            }
                        }
                    }
                }
            }
        }
        assertEquals(0, mismatchCount,
                "Non-scattered positions must be preserved exactly. Mismatches: " + mismatchCount);
    }

    // ── Output is independent of pre-zeroed buffer ──────────────────────────

    @Test
    @DisplayName("Output is identical whether buffer was pre-zeroed or filled with garbage")
    public void testOutputIndependentOfPreZero() {
        INDArray ref = Nd4j.linspace(DataType.FLOAT, 1.0, 1.0, 20).reshape(4, 5);
        INDArray indices = Nd4j.createFromArray(new int[][]{{1}, {3}});
        INDArray updates = Nd4j.createFromArray(new float[][]{
                {-1, -2, -3, -4, -5},
                {-6, -7, -8, -9, -10}
        });

        // Run once (output buffer state is whatever the allocator gave us)
        INDArray result1 = Nd4j.exec(new ScatterNdUpdate(ref.dup(), indices, updates))[0];

        // Run again with a fresh ref copy — output should be identical
        INDArray result2 = Nd4j.exec(new ScatterNdUpdate(ref.dup(), indices, updates))[0];

        assertEquals(result1, result2, "Results must be identical across invocations");

        // Verify non-scattered rows preserved
        for (int c = 0; c < 5; c++) {
            assertEquals(ref.getFloat(0, c), result1.getFloat(0, c), 1e-5,
                    "row 0 col " + c + " must match ref");
            assertEquals(ref.getFloat(2, c), result1.getFloat(2, c), 1e-5,
                    "row 2 col " + c + " must match ref");
        }
        // Verify scattered rows
        assertEquals(-1.0f, result1.getFloat(1, 0), 1e-5);
        assertEquals(-6.0f, result1.getFloat(3, 0), 1e-5);
    }

    // ── Multiple data types ─────────────────────────────────────────────────

    @ParameterizedTest(name = "dtype={0}")
    @EnumSource(value = DataType.class, names = {"FLOAT", "DOUBLE", "HALF"})
    @DisplayName("scatter_nd_update works across data types")
    public void testMultipleDataTypes(DataType dtype) {
        INDArray ref = Nd4j.linspace(dtype, 1.0, 1.0, 10);
        INDArray indices = Nd4j.createFromArray(new int[][]{{3}, {7}});
        INDArray updates = Nd4j.zeros(dtype, 2).assign(-42.0);

        INDArray result = Nd4j.exec(new ScatterNdUpdate(ref, indices, updates))[0];

        assertEquals(dtype, result.dataType(), "output dtype must match input");

        // Check scattered values
        float tol = dtype == DataType.HALF ? 0.1f : 1e-4f;
        assertEquals(-42.0f, result.getFloat(3), tol, "position 3 should be -42");
        assertEquals(-42.0f, result.getFloat(7), tol, "position 7 should be -42");

        // Check preserved values
        assertEquals(1.0f, result.getFloat(0), tol, "position 0 should be preserved");
        assertEquals(2.0f, result.getFloat(1), tol, "position 1 should be preserved");
        assertEquals(5.0f, result.getFloat(4), tol, "position 4 should be preserved");
    }

    // ── Edge case: full overwrite ───────────────────────────────────────────

    @Test
    @DisplayName("Full overwrite: scatter all indices replaces entire content")
    public void testFullOverwrite() {
        INDArray ref = Nd4j.ones(DataType.FLOAT, 5);
        // Scatter at every index
        INDArray indices = Nd4j.createFromArray(new int[][]{{0}, {1}, {2}, {3}, {4}});
        INDArray updates = Nd4j.createFromArray(10.0f, 20.0f, 30.0f, 40.0f, 50.0f);

        INDArray result = Nd4j.exec(new ScatterNdUpdate(ref, indices, updates))[0];

        for (int i = 0; i < 5; i++) {
            assertEquals((i + 1) * 10.0f, result.getFloat(i), 1e-5);
        }
    }

    // ── Edge case: single element ref ───────────────────────────────────────

    @Test
    @DisplayName("Single element ref with scatter")
    public void testSingleElement() {
        INDArray ref = Nd4j.createFromArray(42.0f);
        INDArray indices = Nd4j.createFromArray(new int[][]{{0}});
        INDArray updates = Nd4j.createFromArray(7.0f);

        INDArray result = Nd4j.exec(new ScatterNdUpdate(ref, indices, updates))[0];
        assertEquals(7.0f, result.getFloat(0), 1e-5);
    }

    // ── SameDiff graph execution ────────────────────────────────────────────

    @Test
    @DisplayName("scatter_nd_update via SameDiff produces correct results")
    public void testViaSameDiff() {
        var sd = org.nd4j.autodiff.samediff.SameDiff.create();
        var ref = sd.constant("ref", Nd4j.createFromArray(new float[]{1, 2, 3, 4, 5}));
        var indices = sd.constant("indices", Nd4j.createFromArray(new int[][]{{1}, {4}}));
        var updates = sd.constant("updates", Nd4j.createFromArray(new float[]{-20, -50}));
        var result = sd.scatterNdUpdate(ref, indices, updates);

        var output = sd.output(java.util.Collections.emptyMap(), result.name());
        INDArray out = output.get(result.name());

        assertEquals(1.0f,   out.getFloat(0), 1e-5, "position 0 preserved");
        assertEquals(-20.0f, out.getFloat(1), 1e-5, "position 1 updated");
        assertEquals(3.0f,   out.getFloat(2), 1e-5, "position 2 preserved");
        assertEquals(4.0f,   out.getFloat(3), 1e-5, "position 3 preserved");
        assertEquals(-50.0f, out.getFloat(4), 1e-5, "position 4 updated");
    }

    // ── Repeated execution (DSP steady-state simulation) ────────────────────

    @Test
    @DisplayName("Repeated scatter_nd_update on same-shaped tensors produces correct results each time")
    public void testRepeatedExecution() {
        // Simulates DSP frozen fast path: same shapes, different data each step
        int seqLen = 16, dim = 8;
        for (int step = 0; step < 10; step++) {
            INDArray ref = Nd4j.linspace(DataType.FLOAT, step * 100.0, 1.0, seqLen * dim)
                    .reshape(seqLen, dim);
            int scatterPos = step % seqLen;
            INDArray indices = Nd4j.createFromArray(new int[][]{{scatterPos}});
            INDArray updates = Nd4j.ones(DataType.FLOAT, 1, dim).mul(-1.0f * (step + 1));

            INDArray result = Nd4j.exec(new ScatterNdUpdate(ref, indices, updates))[0];

            // Scattered position should have the update value
            for (int d = 0; d < dim; d++) {
                float expected = -1.0f * (step + 1);
                assertEquals(expected, result.getFloat(scatterPos, d), 1e-4,
                        "step=" + step + " pos=" + scatterPos + " dim=" + d);
            }

            // One non-scattered position should have original ref value
            int checkPos = (scatterPos + 1) % seqLen;
            for (int d = 0; d < dim; d++) {
                float expected = ref.getFloat(checkPos, d);
                assertEquals(expected, result.getFloat(checkPos, d), 1e-4,
                        "step=" + step + " preserved pos=" + checkPos + " dim=" + d);
            }
        }
    }

    // ── Verify ref is NOT modified when running out-of-place ────────────────

    @Test
    @DisplayName("Out-of-place scatter_nd_update does not modify the input ref array")
    public void testRefNotModifiedOutOfPlace() {
        INDArray ref = Nd4j.createFromArray(1.0f, 2.0f, 3.0f, 4.0f, 5.0f);
        INDArray refCopy = ref.dup();
        INDArray indices = Nd4j.createFromArray(new int[][]{{2}});
        INDArray updates = Nd4j.createFromArray(999.0f);

        Nd4j.exec(new ScatterNdUpdate(ref, indices, updates));

        // ref should be unchanged — assign copies to output, not to ref
        for (int i = 0; i < 5; i++) {
            assertEquals(refCopy.getFloat(i), ref.getFloat(i), 1e-5,
                    "ref position " + i + " must not be modified by out-of-place scatter");
        }
    }

    // ── Duplicate-index contract (identical on every backend) ───────────────
    //
    //   scatter_nd / scatter_nd_add / scatter_nd_sub : every duplicate index row contributes
    //                                                  (accumulation, TF semantics).
    //   scatter_nd_update                            : deterministic last-index-wins (the update
    //                                                  with the highest row id is the one kept).
    //   Out-of-range index rows (checkIndices off)   : skipped, never written.
    //
    // Accumulation is deterministic on every backend (CPU, CUDA, Vulkan): per target,
    // acc = +0 in AccT (float for HALF/BFLOAT16, the dtype otherwise), acc = acc +/- update
    // over the target's rows in ascending row order, then z = (Y)((AccT) seed + acc), rounded
    // once. The bit-exact tests at the end of this class check that contract on inexact values.

    private static INDArray scatterNd(INDArray indices, INDArray updates, long... shape) {
        DynamicCustomOp op = DynamicCustomOp.builder("scatter_nd")
                .addInputs(indices, updates, Nd4j.createFromArray(shape))
                .build();
        return Nd4j.exec(op)[0];
    }

    private static int[][] cyclicIndices(int rows, int targets) {
        int[][] indices = new int[rows][1];
        for (int u = 0; u < rows; u++) {
            indices[u][0] = u % targets;
        }
        return indices;
    }

    @Test
    @DisplayName("scatter_nd_update: duplicate indices keep the last update (1-D)")
    public void testUpdateDuplicateIndicesLastWins1d() {
        INDArray ref = Nd4j.createFromArray(0.0f, 0.0f, 0.0f, 0.0f, 0.0f);
        INDArray indices = Nd4j.createFromArray(new int[][]{{1}, {3}, {1}, {1}, {3}});
        INDArray updates = Nd4j.createFromArray(10.0f, 20.0f, 30.0f, 40.0f, 50.0f);

        INDArray result = Nd4j.exec(new ScatterNdUpdate(ref, indices, updates))[0];

        assertEquals(Nd4j.createFromArray(0.0f, 40.0f, 0.0f, 50.0f, 0.0f), result);
    }

    @Test
    @DisplayName("scatter_nd_update: duplicate slice indices keep the last slice (2-D)")
    public void testUpdateDuplicateSlicesLastWins2d() {
        INDArray ref = Nd4j.zeros(DataType.FLOAT, 3, 4);
        INDArray indices = Nd4j.createFromArray(new long[][]{{2}, {0}, {2}});
        INDArray updates = Nd4j.createFromArray(new float[][]{
                {1, 1, 1, 1},
                {2, 2, 2, 2},
                {3, 3, 3, 3}});

        INDArray result = Nd4j.exec(new ScatterNdUpdate(ref, indices, updates))[0];

        assertEquals(Nd4j.createFromArray(new float[][]{
                {2, 2, 2, 2},
                {0, 0, 0, 0},
                {3, 3, 3, 3}}), result);
    }

    @Test
    @DisplayName("scatter_nd_update: many duplicates resolve to the highest row id")
    public void testUpdateManyDuplicatesLastWins() {
        int rows = 4096;
        int targets = 8;
        float[] values = new float[rows];
        for (int u = 0; u < rows; u++) {
            values[u] = u;
        }
        INDArray ref = Nd4j.zeros(DataType.FLOAT, targets);
        INDArray indices = Nd4j.createFromArray(cyclicIndices(rows, targets));
        INDArray updates = Nd4j.createFromArray(values);

        INDArray result = Nd4j.exec(new ScatterNdUpdate(ref, indices, updates))[0];

        for (int t = 0; t < targets; t++) {
            assertEquals(rows - targets + t, result.getFloat(t), 0.0f, "target " + t);
        }
    }

    @Test
    @DisplayName("scatter_nd: duplicate indices accumulate (float and int)")
    public void testScatterNdDuplicateIndicesAccumulate() {
        INDArray floatResult = scatterNd(
                Nd4j.createFromArray(new int[][]{{0}, {2}, {0}, {4}, {0}}),
                Nd4j.createFromArray(1.0f, 2.0f, 4.0f, 8.0f, 16.0f),
                5);
        assertEquals(Nd4j.createFromArray(21.0f, 0.0f, 2.0f, 0.0f, 8.0f), floatResult);

        INDArray intResult = scatterNd(
                Nd4j.createFromArray(new long[][]{{1}, {1}, {0}, {1}}),
                Nd4j.createFromArray(5, -2, 7, 10),
                3);
        assertEquals(Nd4j.createFromArray(7, 13, 0), intResult);
    }

    @Test
    @DisplayName("scatter_nd: many duplicates accumulate exactly")
    public void testScatterNdManyDuplicatesAccumulate() {
        int rows = 4096;
        int targets = 8;
        INDArray result = scatterNd(
                Nd4j.createFromArray(cyclicIndices(rows, targets)),
                Nd4j.ones(DataType.FLOAT, rows),
                targets);
        for (int t = 0; t < targets; t++) {
            assertEquals(rows / targets, result.getFloat(t), 0.0f, "target " + t);
        }
    }

    @Test
    @DisplayName("scatter_nd_add: duplicate indices accumulate onto ref")
    public void testScatterNdAddDuplicateIndices() {
        INDArray ref = Nd4j.createFromArray(1.0f, 1.0f, 1.0f, 1.0f, 1.0f);
        INDArray indices = Nd4j.createFromArray(new int[][]{{1}, {1}, {3}});
        INDArray updates = Nd4j.createFromArray(2.0f, 4.0f, 8.0f);

        INDArray result = Nd4j.exec(new ScatterNdAdd(ref, indices, updates))[0];

        assertEquals(Nd4j.createFromArray(1.0f, 7.0f, 1.0f, 9.0f, 1.0f), result);
    }

    @Test
    @DisplayName("scatter_nd_sub: duplicate indices accumulate onto ref")
    public void testScatterNdSubDuplicateIndices() {
        INDArray ref = Nd4j.createFromArray(10.0f, 10.0f, 10.0f);
        INDArray indices = Nd4j.createFromArray(new int[][]{{0}, {0}, {2}, {0}});
        INDArray updates = Nd4j.createFromArray(1.0f, 2.0f, 3.0f, 4.0f);

        INDArray result = Nd4j.exec(new ScatterNdSub(ref, indices, updates))[0];

        assertEquals(Nd4j.createFromArray(3.0f, 10.0f, 7.0f), result);
    }

    @Test
    @DisplayName("scatter_nd_add / scatter_nd_update: out-of-range rows are skipped")
    public void testOutOfRangeRowsSkipped() {
        INDArray indices = Nd4j.createFromArray(new int[][]{{0}, {5}, {-1}, {2}});
        INDArray updates = Nd4j.createFromArray(1.0f, 2.0f, 3.0f, 4.0f);

        INDArray added = Nd4j.exec(new ScatterNdAdd(
                Nd4j.createFromArray(1.0f, 1.0f, 1.0f), indices, updates))[0];
        assertEquals(Nd4j.createFromArray(2.0f, 1.0f, 5.0f), added);

        INDArray updated = Nd4j.exec(new ScatterNdUpdate(
                Nd4j.createFromArray(1.0f, 1.0f, 1.0f), indices, updates))[0];
        assertEquals(Nd4j.createFromArray(1.0f, 1.0f, 4.0f), updated);
    }

    @Test
    @DisplayName("scatter_nd_add / scatter_nd_sub / scatter_nd_update: empty indices copy the ref")
    public void testEmptyIndicesCopyTheRef() {
        INDArray ref = Nd4j.createFromArray(new float[][]{{1, 2, 3}, {4, 5, 6}});
        for (String op : new String[]{"scatter_nd_add", "scatter_nd_sub", "scatter_nd_update"}) {
            // A separate output that starts as a decoy must end up equal to the ref.
            INDArray z = Nd4j.valueArrayOf(new long[]{2, 3}, -7.0, DataType.FLOAT);
            Nd4j.exec(DynamicCustomOp.builder(op)
                    .addInputs(ref, Nd4j.create(DataType.INT, 0, 1), Nd4j.create(DataType.FLOAT, 0, 3))
                    .addOutputs(z)
                    .build());
            assertEquals(ref, z, op + ": separate output");
        }
    }

    // ── View inputs (offset, stepped and transposed) ────────────────────────

    /** base [4,6] = 1..24; returns rows 1..2, columns 0,2,4 => [[7,9,11],[13,15,17]] (offset + stepped view). */
    private static INDArray steppedRefView() {
        INDArray base = Nd4j.linspace(DataType.FLOAT, 1.0, 1.0, 24).reshape('c', 4, 6);
        INDArray view = base.get(NDArrayIndex.interval(1, 3), NDArrayIndex.interval(0, 2, 6));
        assertEquals(Nd4j.createFromArray(new float[][]{{7, 9, 11}, {13, 15, 17}}), view);
        return view;
    }

    /** Offset view of an int matrix: [[0,1],[1,2],[0,1]]. */
    private static INDArray offsetIndicesView() {
        INDArray base = Nd4j.createFromArray(new int[][]{{9, 9}, {0, 1}, {1, 2}, {0, 1}, {9, 9}});
        INDArray view = base.get(NDArrayIndex.interval(1, 4), NDArrayIndex.all());
        assertEquals(Nd4j.createFromArray(new int[][]{{0, 1}, {1, 2}, {0, 1}}), view);
        return view;
    }

    /** Stride-2 view: [100, 200, 300]. */
    private static INDArray steppedUpdatesView() {
        INDArray base = Nd4j.createFromArray(100.0f, -1.0f, 200.0f, -1.0f, 300.0f, -1.0f);
        INDArray view = base.get(NDArrayIndex.interval(0, 2, 6));
        assertEquals(Nd4j.createFromArray(100.0f, 200.0f, 300.0f), view);
        return view;
    }

    @Test
    @DisplayName("scatter_nd_update: view ref/indices/updates with duplicates (last wins)")
    public void testUpdateDuplicatesOnViews() {
        INDArray ref = steppedRefView();
        INDArray refBefore = ref.dup();

        INDArray result = Nd4j.exec(new ScatterNdUpdate(ref, offsetIndicesView(), steppedUpdatesView()))[0];

        assertEquals(Nd4j.createFromArray(new float[][]{{7, 300, 11}, {13, 15, 200}}), result);
        assertEquals(refBefore, ref, "out-of-place scatter must not modify the ref view");
    }

    @Test
    @DisplayName("scatter_nd_add: view ref/indices/updates with duplicates (accumulate)")
    public void testAddDuplicatesOnViews() {
        INDArray result = Nd4j.exec(new ScatterNdAdd(steppedRefView(), offsetIndicesView(), steppedUpdatesView()))[0];

        assertEquals(Nd4j.createFromArray(new float[][]{{7, 409, 11}, {13, 15, 217}}), result);
    }

    @Test
    @DisplayName("scatter_nd: transposed (F-order view) updates with duplicate slice indices")
    public void testScatterNdTransposedUpdates() {
        // updates.transpose() == [[1,2,3],[4,5,6],[7,8,9]]
        INDArray updates = Nd4j.createFromArray(new float[][]{{1, 4, 7}, {2, 5, 8}, {3, 6, 9}}).transpose();
        assertEquals(1L, updates.stride(0), "transposed view: column-major strides");
        INDArray indices = Nd4j.createFromArray(new int[][]{{1}, {0}, {1}});

        INDArray result = scatterNd(indices, updates, 2, 3);

        assertEquals(Nd4j.createFromArray(new float[][]{{4, 5, 6}, {8, 10, 12}}), result);
    }

    // ── Deterministic AccT fold, bit-exact on inexact values ───────────────

    private static final int DETERMINISM_RUNS = 5;

    /** Row targets with a few out-of-range rows (index == targets, and -1) that must be skipped. */
    private static int[] foldRowTargets(int rows, int targets) {
        int[] rowTargets = new int[rows];
        for (int u = 0; u < rows; u++) {
            if (u % 1000 == 999) {
                rowTargets[u] = targets;
            } else if (u % 777 == 776) {
                rowTargets[u] = -1;
            } else {
                rowTargets[u] = Math.floorMod(u * 31 + u / 7, targets);
            }
        }
        return rowTargets;
    }

    /** Inexact, mixed-sign values: their row-order float sum differs from most other orders. */
    private static double[] foldValues(int length, int salt) {
        double[] values = new double[length];
        for (int i = 0; i < length; i++) {
            values[i] = (Math.floorMod(i * 7919 + salt * 104729, 1999) - 999) * 1.0e-3 + 0.1 / (1 + (i % 13));
        }
        return values;
    }

    /** The stored values of {@code array}, widened exactly to double. */
    private static double[] stored(INDArray array) {
        double[] values = new double[(int) array.length()];
        for (int i = 0; i < values.length; i++) {
            values[i] = array.getDouble(i);
        }
        return values;
    }

    /** IEEE binary16 round-to-nearest-even of {@code value}, widened back to float. */
    private static float roundToHalf(float value) {
        if (Float.isNaN(value) || Float.isInfinite(value)) {
            return value;
        }
        float magnitude = Math.abs(value);
        if (magnitude >= 65520.0f) {
            return Math.copySign(Float.POSITIVE_INFINITY, value);
        }
        int exponent = Math.max(Math.getExponent(magnitude), -14);
        float quantum = Math.scalb(1.0f, exponent - 10);
        float rounded = (float) Math.rint(magnitude / quantum) * quantum;
        return Math.copySign(rounded, value);
    }

    /** bfloat16 round-to-nearest-even of {@code value} (libnd4j bfloat16.h), widened back to float. */
    private static float roundToBfloat16(float value) {
        if (Float.isNaN(value)) {
            return value;
        }
        int bits = Float.floatToRawIntBits(value);
        bits += 0x7fff + ((bits >>> 16) & 1);
        return Float.intBitsToFloat(bits & 0xffff0000);
    }

    /**
     * The cross-backend scatter_nd fold for {@code type}: per touched target, acc = +0 in AccT,
     * acc = acc +/- update over the target's valid rows in ascending row order, z = (Y)(seed + acc).
     * Untouched targets keep the seed. {@code slice} elements per row.
     */
    private static double[] scatterFoldReference(DataType type, double[] seed, int[] rowTargets,
                                                 double[] updates, int slice, boolean subtract) {
        int targets = seed.length / slice;
        boolean[] touched = new boolean[seed.length];
        double[] accDouble = new double[seed.length];
        float[] accFloat = new float[seed.length];
        for (int u = 0; u < rowTargets.length; u++) {
            int target = rowTargets[u];
            if (target < 0 || target >= targets) {
                continue;
            }
            for (int s = 0; s < slice; s++) {
                int at = target * slice + s;
                double update = updates[u * slice + s];
                touched[at] = true;
                if (type == DataType.DOUBLE) {
                    accDouble[at] = subtract ? accDouble[at] - update : accDouble[at] + update;
                } else {
                    float narrow = (float) update;
                    accFloat[at] = subtract ? accFloat[at] - narrow : accFloat[at] + narrow;
                }
            }
        }
        double[] expected = seed.clone();
        for (int i = 0; i < expected.length; i++) {
            if (!touched[i]) {
                continue;
            }
            if (type == DataType.DOUBLE) {
                expected[i] = seed[i] + accDouble[i];
                continue;
            }
            float sum = (float) seed[i] + accFloat[i];
            if (type == DataType.HALF) {
                sum = roundToHalf(sum);
            } else if (type == DataType.BFLOAT16) {
                sum = roundToBfloat16(sum);
            }
            expected[i] = sum;
        }
        return expected;
    }

    private static void assertBitExact(double[] expected, INDArray actual, String label) {
        assertEquals(expected.length, actual.length(), label + ": length");
        for (int i = 0; i < expected.length; i++) {
            double value = actual.getDouble(i);
            final int at = i;
            assertEquals(Double.doubleToLongBits(expected[i]), Double.doubleToLongBits(value),
                    () -> label + ": element " + at + " expected " + expected[at] + " but was " + value);
        }
    }

    @ParameterizedTest(name = "dtype={0}")
    @EnumSource(value = DataType.class, names = {"FLOAT", "DOUBLE", "HALF", "BFLOAT16"})
    @DisplayName("scatter_nd / _add / _sub: row-order AccT fold is bit-exact and identical across runs")
    public void testScatterNdFamilyFoldIsBitExactAndDeterministic(DataType type) {
        int[][] shapes = {{4096, 8}, {100_000, 3}};
        for (int[] shape : shapes) {
            int rows = shape[0];
            int targets = shape[1];
            int[] rowTargets = foldRowTargets(rows, targets);
            int[][] indexRows = new int[rows][1];
            for (int u = 0; u < rows; u++) {
                indexRows[u][0] = rowTargets[u];
            }
            INDArray indices = Nd4j.createFromArray(indexRows);
            INDArray updates = Nd4j.createFromArray(foldValues(rows, 1)).castTo(type);
            INDArray seed = Nd4j.createFromArray(foldValues(targets, 2)).castTo(type);
            double[] storedUpdates = stored(updates);
            double[] storedSeed = stored(seed);
            String size = rows + " rows -> " + targets + " targets, " + type;

            double[] scatterExpected = scatterFoldReference(
                    type, new double[targets], rowTargets, storedUpdates, 1, false);
            double[] addExpected = scatterFoldReference(
                    type, storedSeed, rowTargets, storedUpdates, 1, false);
            double[] subExpected = scatterFoldReference(
                    type, storedSeed, rowTargets, storedUpdates, 1, true);
            for (int run = 0; run < DETERMINISM_RUNS; run++) {
                String label = size + ", run " + run;
                INDArray scattered = scatterNd(indices, updates, targets);
                assertEquals(type, scattered.dataType(), label + ": scatter_nd dtype");
                assertBitExact(scatterExpected, scattered, "scatter_nd " + label);
                assertBitExact(addExpected,
                        Nd4j.exec(new ScatterNdAdd(seed, indices, updates))[0],
                        "scatter_nd_add " + label);
                assertBitExact(subExpected,
                        Nd4j.exec(new ScatterNdSub(seed, indices, updates))[0],
                        "scatter_nd_sub " + label);
            }
            assertBitExact(storedSeed, seed, size + ": the seed input must not be modified");
        }
    }

    @ParameterizedTest(name = "dtype={0}")
    @EnumSource(value = DataType.class, names = {"FLOAT", "DOUBLE", "HALF", "BFLOAT16"})
    @DisplayName("scatter_nd_update: 100k duplicate rows keep the last valid row on every run")
    public void testScatterNdUpdateLastRowWinsDeterministically(DataType type) {
        int rows = 100_000;
        int targets = 3;
        int[] rowTargets = foldRowTargets(rows, targets);
        int[][] indexRows = new int[rows][1];
        for (int u = 0; u < rows; u++) {
            indexRows[u][0] = rowTargets[u];
        }
        INDArray indices = Nd4j.createFromArray(indexRows);
        INDArray updates = Nd4j.createFromArray(foldValues(rows, 3)).castTo(type);
        INDArray ref = Nd4j.createFromArray(foldValues(targets, 4)).castTo(type);
        double[] storedUpdates = stored(updates);
        double[] expected = stored(ref);
        for (int u = 0; u < rows; u++) {
            if (rowTargets[u] >= 0 && rowTargets[u] < targets) {
                expected[rowTargets[u]] = storedUpdates[u];
            }
        }
        for (int run = 0; run < DETERMINISM_RUNS; run++) {
            assertBitExact(expected, Nd4j.exec(new ScatterNdUpdate(ref, indices, updates))[0],
                    "scatter_nd_update " + type + ", run " + run);
        }
    }

    // ── Small row counts (Vulkan's single fused dispatch; CUDA/CPU parity) ──

    /** Row targets for a small scatter: a cyclic mix with one row past the end and one negative row. */
    private static int[] smallRowTargets(int rows, int targets) {
        int[] rowTargets = new int[rows];
        for (int u = 0; u < rows; u++) {
            rowTargets[u] = Math.floorMod(u * 11 + u / 5, targets);
        }
        if (rows > 2) {
            rowTargets[1] = targets;
            rowTargets[rows - 2] = -1;
        }
        return rowTargets;
    }

    @ParameterizedTest(name = "dtype={0}")
    @EnumSource(value = DataType.class, names = {"FLOAT", "DOUBLE", "HALF", "BFLOAT16"})
    @DisplayName("scatter_nd / _add / _sub: small row counts fold bit-exactly in row order on every backend")
    public void testScatterNdFamilySmallRowsBitExact(DataType type) {
        // 3..256 rows: every row count a Vulkan device folds in one fused dispatch; CPU and CUDA must
        // produce the same bits (acc = +0 in AccT, row order, one rounding onto the seed).
        int[][] shapes = {{3, 5}, {40, 6}, {255, 16}, {256, 16}};
        for (int[] shape : shapes) {
            int rows = shape[0];
            int targets = shape[1];
            int[] rowTargets = smallRowTargets(rows, targets);
            int[][] indexRows = new int[rows][1];
            for (int u = 0; u < rows; u++) {
                indexRows[u][0] = rowTargets[u];
            }
            INDArray indices = Nd4j.createFromArray(indexRows);
            INDArray updates = Nd4j.createFromArray(foldValues(rows, 5)).castTo(type);
            INDArray seed = Nd4j.createFromArray(foldValues(targets, 6)).castTo(type);
            double[] storedUpdates = stored(updates);
            double[] storedSeed = stored(seed);
            String size = rows + " rows -> " + targets + " targets, " + type;
            double[] scatterExpected = scatterFoldReference(
                    type, new double[targets], rowTargets, storedUpdates, 1, false);
            double[] addExpected = scatterFoldReference(type, storedSeed, rowTargets, storedUpdates, 1, false);
            double[] subExpected = scatterFoldReference(type, storedSeed, rowTargets, storedUpdates, 1, true);
            for (int run = 0; run < DETERMINISM_RUNS; run++) {
                String label = size + ", run " + run;
                assertBitExact(scatterExpected, scatterNd(indices, updates, targets), "scatter_nd " + label);
                assertBitExact(addExpected, Nd4j.exec(new ScatterNdAdd(seed, indices, updates))[0],
                        "scatter_nd_add " + label);
                assertBitExact(subExpected, Nd4j.exec(new ScatterNdSub(seed, indices, updates))[0],
                        "scatter_nd_sub " + label);
            }
            assertBitExact(storedSeed, seed, size + ": the seed input must not be modified");
        }
    }

    @Test
    @DisplayName("scatter_nd_add: BOOL is rejected (not a declared dtype) on every backend")
    public void testScatterNdAddRejectsBool() {
        INDArray ref = Nd4j.createFromArray(true, false, true);
        INDArray indices = Nd4j.createFromArray(new int[][]{{0}, {2}});
        INDArray updates = Nd4j.createFromArray(true, true);
        INDArray z = Nd4j.create(DataType.BOOL, 3);
        assertThrows(RuntimeException.class, () -> Nd4j.exec(DynamicCustomOp.builder("scatter_nd_add")
                .addInputs(ref, indices, updates)
                .addOutputs(z)
                .build()));
        assertEquals(Nd4j.createFromArray(true, false, true), ref, "the rejected op must not touch its input");
    }

    @ParameterizedTest(name = "dtype={0}")
    @EnumSource(value = DataType.class, names = {"FLOAT", "DOUBLE", "HALF", "BFLOAT16"})
    @DisplayName("INT64 scatter indices: no truncation, ordered folds and last-row wins in fused/staged paths")
    public void testScatterNdInt64IndexParity(DataType type) {
        // Small U exercises the one-workgroup fused path; 4097 crosses local
        // chunk boundaries. Huge index VALUES need no huge tensor allocation.
        for (int rows : new int[]{3, 33, 4097}) {
            int targets = 5;
            int[] rowTargets = smallRowTargets(rows, targets);
            long[][] indexRows = new long[rows][1];
            for (int u = 0; u < rows; u++) {
                indexRows[u][0] = rowTargets[u] < 0 ? Long.MIN_VALUE
                        : rowTargets[u] >= targets ? (1L << 32) + 1 : rowTargets[u];
            }
            INDArray indices = Nd4j.createFromArray(indexRows);
            assertEquals(DataType.LONG, indices.dataType());
            INDArray updates = Nd4j.createFromArray(foldValues(rows, 5)).castTo(type);
            INDArray seed = Nd4j.createFromArray(foldValues(targets, 6)).castTo(type);
            double[] storedUpdates = stored(updates);
            double[] storedSeed = stored(seed);
            double[] assignExpected = storedSeed.clone();
            for (int u = 0; u < rows; u++) {
                if (rowTargets[u] >= 0 && rowTargets[u] < targets) {
                    assignExpected[rowTargets[u]] = storedUpdates[u];
                }
            }
            double[] zeroExpected = scatterFoldReference(
                    type, new double[targets], rowTargets, storedUpdates, 1, false);
            double[] addExpected = scatterFoldReference(
                    type, storedSeed, rowTargets, storedUpdates, 1, false);
            double[] subExpected = scatterFoldReference(
                    type, storedSeed, rowTargets, storedUpdates, 1, true);
            for (int run = 0; run < DETERMINISM_RUNS; run++) {
                String label = "INT64 indices, " + rows + " rows, " + type + ", run " + run;
                assertBitExact(zeroExpected, scatterNd(indices, updates, targets), label + " scatter_nd");
                assertBitExact(addExpected, Nd4j.exec(new ScatterNdAdd(seed, indices, updates))[0],
                        label + " scatter_nd_add");
                assertBitExact(subExpected, Nd4j.exec(new ScatterNdSub(seed, indices, updates))[0],
                        label + " scatter_nd_sub");
                assertBitExact(assignExpected, Nd4j.exec(new ScatterNdUpdate(seed, indices, updates))[0],
                        label + " scatter_nd_update");
            }
            assertBitExact(storedSeed, seed, "INT64 indices: seed input remains untouched");
        }
    }

    @Test
    @DisplayName("INT64 scatter checkIndices rejects huge values before writing the output")
    public void testScatterNdInt64IndexValidationLeavesOutputUntouched() {
        INDArray seed = Nd4j.createFromArray(1.0f, 2.0f, 3.0f, 4.0f, 5.0f);
        INDArray indices = Nd4j.createFromArray(new long[][]{
                {1}, {(1L << 32) + 1}, {Long.MIN_VALUE}, {Long.MAX_VALUE}});
        INDArray updates = Nd4j.createFromArray(10.0f, 20.0f, 30.0f, 40.0f);
        for (String op : new String[]{"scatter_nd_add", "scatter_nd_sub", "scatter_nd_update"}) {
            INDArray output = Nd4j.valueArrayOf(new long[]{5}, -17.0, DataType.FLOAT);
            INDArray untouched = output.dup();
            assertThrows(RuntimeException.class, () -> Nd4j.exec(DynamicCustomOp.builder(op)
                    .addInputs(seed, indices, updates)
                    .addOutputs(output)
                    .addBooleanArguments(false, true)
                    .build()), op + ": invalid LONG indices must be rejected");
            assertEquals(untouched, output, op + ": rejected call must not write output");
        }
    }

    private static String vulkanScatterSource(String file) throws IOException {
        Path directory = Paths.get("").toAbsolutePath();
        while (directory != null) {
            Path source = directory.resolve("libnd4j/include/graph/vulkan").resolve(file);
            if (Files.isRegularFile(source)) {
                return Files.readString(source);
            }
            directory = directory.getParent();
        }
        throw new AssertionError("Cannot locate Vulkan scatter source " + file);
    }

    private static String sourceRegion(String source, String start, String end) {
        int first = source.indexOf(start);
        assertTrue(first >= 0, "Missing source region " + start);
        int last = source.indexOf(end, first + start.length());
        assertTrue(last > first, "Missing source region end " + end);
        return source.substring(first, last);
    }

    @Test
    @DisplayName("Vulkan scatter source contract: width-selected keys survive every deterministic stage")
    public void testVulkanScatterWideIndexSourceContract() throws IOException {
        // Large target/row bounds are compile-time geometry: verify the real
        // source contract without attempting multi-gigabyte allocations.
        String recorder = vulkanScatterSource("VulkanSegmentRecorder.cpp");
        String plan = sourceRegion(recorder, "  bool planScatter(", "  bool buildScatterNd(");
        assertTrue(plan.contains("targetCount > std::numeric_limits<int32_t>::max()"));
        assertTrue(plan.contains("rows > std::numeric_limits<int32_t>::max()"));
        assertTrue(plan.contains("wideKeys && !caps_.int64"), "wide keys must require shaderInt64");
        assertTrue(plan.contains("keyType = wideKeys ? \"i64\" : \"i32\""));
        assertTrue(plan.contains("targets = scratch({rows}, keyType)"));
        assertTrue(plan.contains("rowIds = scratch({rows}, keyType)"));
        assertTrue(plan.contains("rows * depth > std::numeric_limits<int32_t>::max()"));
        assertTrue(plan.contains("status = scratch({1}, statusType)"), "validation counts must not wrap");
        assertTrue(plan.contains("nd4j.scatter_index_type = "), "FUSED needs the same explicit key type");
        assertTrue(plan.contains("scatterChunkWorkgroup(pairBytes,"));
        assertTrue(plan.contains("bytesPerInvocation = 2 * pairBytes +"));
        assertTrue(plan.contains("rows <= chunk && !(check && copySeed)"), "keep ordinary decode fused");
        assertTrue(plan.contains("padded scatter sort extent exceeds"), "reject unrepresentable padding");
        assertTrue(plan.contains("scatter key scratch byte size exceeds"), "reject byte-count overflow");

        String lowering = vulkanScatterSource("VulkanOpLowerings.cpp");
        String pairs = sourceRegion(lowering, "static std::pair<mlir::Value, mlir::Value> generalScatterFlipPair(",
                "static void generalScatterExchange(");
        assertEquals(2, pairs.split("positionType = t.getType\\(\\)", -1).length - 1);
        assertFalse(pairs.contains("b.getI32Type()"), "global comparator positions must not narrow");
        String key = sourceRegion(lowering, "static mlir::LogicalResult lowerGeneralScatterKey(",
                "static mlir::LogicalResult lowerGeneralScatterSort(");
        assertTrue(key.contains("IndexCastOp>(l, keyType, tuple.linear)"));
        assertTrue(key.contains("IndexCastOp>(l, keyType, p)"));
        assertTrue(key.contains("generalScatterKeysFit(keyType, rows, boundsAttr.asArrayRef())"));
        String sort = sourceRegion(lowering, "static mlir::LogicalResult lowerGeneralScatterSort(",
                "static mlir::LogicalResult lowerGeneralScatterLocal(");
        assertTrue(sort.contains("IndexCastUIOp>(l, keyType, item)"));
        String local = sourceRegion(lowering, "static mlir::LogicalResult lowerGeneralScatterLocal(",
                "static mlir::LogicalResult lowerGeneralScatterStatus(");
        assertTrue(local.contains("addWorkgroupScratch(rewriter, loc, keyType, chunk)"));
        assertTrue(local.contains("generalScatterNoKey(keyType)"));
        String status = sourceRegion(lowering, "static mlir::LogicalResult lowerGeneralScatterStatus(",
                "static void generalScatterFoldHead(");
        assertTrue(status.contains("addWorkgroupScratch(rewriter, loc, countType, c.block)"));
        assertTrue(status.contains("rows > generalScatterNoKey(countType) / depth"));
        String fold = sourceRegion(lowering, "static mlir::LogicalResult lowerGeneralScatterFold(",
                "static mlir::LogicalResult lowerGeneralScatterFused(");
        assertTrue(fold.contains("keyType = getElementType(c.in(1).getType())"));
        assertTrue(fold.contains("getElementType(c.in(2).getType()) != keyType"));
        String fused = sourceRegion(lowering, "static mlir::LogicalResult lowerGeneralScatterFused(",
                "static mlir::LogicalResult lowerGeneralScatterTad(");
        assertTrue(fused.contains("getAttrOfType<mlir::TypeAttr>(\"nd4j.scatter_index_type\")"));
        assertTrue(fused.contains("addWorkgroupScratch(rewriter, loc, keyType, length)"));
        assertFalse(fused.contains("IndexCastOp>(nl, i32, tuple.linear)"));
        assertFalse(lowering.contains("L <= 2^31"), "obsolete narrow-only geometry claim");
        // The shared gate/readback contract must be integrated with the
        // scatter stages before any wide checkIndices plan may execute.
        String gate = sourceRegion(lowering, "static bool generalGateWellFormed(",
                "static void generalGated(");
        assertTrue(gate.contains("isInteger(64)"), "shared status gates must admit i64 counts");
        String gated = sourceRegion(lowering, "static void generalGated(",
                "static mlir::LogicalResult lowerGeneralCopy(");
        assertFalse(gated.contains("generalIntConst(b, l, b.getI32Type(), 0)"),
                "compare the status in its own width");
        String readback = sourceRegion(recorder, "bool VulkanSegmentRecorder::checkReplayStatus(",
                "}  // namespace graph");
        assertTrue(readback.contains("int64_t count"), "wide validation count must survive readback");
        assertTrue(readback.contains("elementBytes"), "readback must know the status element width");
    }

    private static int scatterKeyBits(long targetCount, long rows) {
        return targetCount > Integer.MAX_VALUE || rows > Integer.MAX_VALUE ? 64 : 32;
    }

    @Test
    @DisplayName("Vulkan scatter geometry: signed sentinels and flip/half pairs across 31/32-bit boundaries")
    public void testVulkanScatterWideIndexGeometry() {
        assertEquals(32, scatterKeyBits(Integer.MAX_VALUE, Integer.MAX_VALUE));
        assertEquals(64, scatterKeyBits((long) Integer.MAX_VALUE + 1, 3));
        assertEquals(64, scatterKeyBits(3, (long) Integer.MAX_VALUE + 1));
        assertEquals(64, scatterKeyBits((1L << 32) + 1, (1L << 32) + 1));
        // The first target requiring i64 is the OLD skipped-row sentinel.
        long firstWideTarget = Integer.MAX_VALUE;
        assertTrue(firstWideTarget < Long.MAX_VALUE);
        long highestTarget = Long.MAX_VALUE - 1;
        assertTrue(highestTarget < Long.MAX_VALUE);
        for (int k : new int[]{31, 32, 33, 62}) {
            long length = 1L << k;
            for (long t : new long[]{0, 1, length / 4 + 3, length / 2 - 1}) {
                long belowMask = (1L << (k - 1)) - 1;
                long lo = ((t >>> (k - 1)) << k) | (t & belowMask);
                long hi = lo ^ (length - 1);
                assertEquals(length - 1 - lo, hi, "flip reflection at k=" + k);
                assertTrue(lo < hi && hi < length, "flip pair range at k=" + k);
                for (int j : new int[]{0, k - 2, k - 1}) {
                    long bit = 1L << j;
                    long halfLo = ((t >>> j) << (j + 1)) | (t & (bit - 1));
                    long halfHi = halfLo | bit;
                    assertEquals(((t & ~(bit - 1)) << 1) | (t & (bit - 1)), halfLo);
                    assertEquals(halfLo + bit, halfHi);
                    assertTrue(halfLo < halfHi && halfHi < length, "half pair range at j=" + j);
                }
            }
        }
    }

    // ── Non-ND scatter family: scatter_add / _sub / _mul / _div / _max / _min / _upd ──
    //
    // Index i names z's dim-0 slice; rows sharing an index apply in ascending row order, one rounding
    // per step (z = z op u), on every backend; out-of-range rows are skipped.

    private static final String[] SCATTER_OPS =
            {"scatter_add", "scatter_sub", "scatter_mul", "scatter_div", "scatter_max", "scatter_min", "scatter_upd"};

    /** z = z op u in float, the step every backend applies per row. */
    private static float applyStep(String op, float z, float u) {
        switch (op) {
            case "scatter_add": return z + u;
            case "scatter_sub": return z - u;
            case "scatter_mul": return z * u;
            case "scatter_div": return z / u;
            // MaxPairwise / MinPairwise: z > u ? z : u (a NaN on either side yields u).
            case "scatter_max": return z > u ? z : u;
            case "scatter_min": return z < u ? z : u;
            case "scatter_upd": return u;
            case "add": return z + u;
            case "sub": return z - u;
            case "mul": return z * u;
            case "div": return z / u;
            case "rsub": return u - z;
            case "rdiv": return u / z;
            case "assign": return u;
            default: throw new IllegalArgumentException(op);
        }
    }

    /** The row-order chain over float rows of {@code slice} elements; rows outside the output are skipped. */
    private static float[] applyChain(String op, float[] seed, int[] rowTargets, float[] updates, int slice) {
        float[] z = seed.clone();
        int targets = seed.length / slice;
        for (int u = 0; u < rowTargets.length; u++) {
            int target = rowTargets[u];
            if (target < 0 || target >= targets) {
                continue;
            }
            for (int s = 0; s < slice; s++) {
                z[target * slice + s] = applyStep(op, z[target * slice + s], updates[u * slice + s]);
            }
        }
        return z;
    }

    private static void assertFloats(float[] expected, INDArray actual, float relativeTolerance, String label) {
        assertEquals(expected.length, actual.length(), label + ": length");
        INDArray flat = actual.reshape(actual.length());
        for (int i = 0; i < expected.length; i++) {
            float got = flat.getFloat(i);
            float want = expected[i];
            final int at = i;
            if (Float.isNaN(want)) {
                assertTrue(Float.isNaN(got), () -> label + ": element " + at + " expected NaN but was " + got);
            } else if (relativeTolerance == 0.0f) {
                assertEquals(Float.floatToIntBits(want), Float.floatToIntBits(got),
                        () -> label + ": element " + at + " expected " + want + " but was " + got);
            } else {
                assertEquals(want, got, relativeTolerance * Math.max(1.0f, Math.abs(want)),
                        () -> label + ": element " + at);
            }
        }
    }

    @Test
    @DisplayName("scatter_add/_sub/_mul/_div/_max/_min/_upd: duplicate rows apply in row order, input untouched")
    public void testScatterFamilyAppliesDuplicateRowsInRowOrder() {
        int[] rowTargets = {1, 3, 1, 0, 6, 1};
        int[] indexValues = rowTargets.clone();
        float[] seed = new float[12];
        for (int i = 0; i < seed.length; i++) {
            seed[i] = 0.35f + 0.13f * Math.floorMod(i * 7, 17);
        }
        float[] updates = new float[rowTargets.length * 3];
        for (int i = 0; i < updates.length; i++) {
            updates[i] = 0.5f + 0.09f * Math.floorMod(i * 7 + 3, 17);
        }
        for (String op : SCATTER_OPS) {
            // IEEE division is exact on CPU/CUDA; Vulkan's OpFDiv is specified to 2.5 ULP.
            float tolerance = op.equals("scatter_div") ? 2.0e-6f : 0.0f;
            float[] expected = applyChain(op, seed, rowTargets, updates, 3);
            for (int run = 0; run < DETERMINISM_RUNS; run++) {
                INDArray ref = Nd4j.create(seed, new long[]{4, 3}, DataType.FLOAT);
                INDArray z = Nd4j.valueArrayOf(new long[]{4, 3}, -7.0, DataType.FLOAT);
                Nd4j.exec(DynamicCustomOp.builder(op)
                        .addInputs(ref, Nd4j.createFromArray(indexValues),
                                Nd4j.create(updates, new long[]{rowTargets.length, 3}, DataType.FLOAT))
                        .addOutputs(z)
                        .build());
                assertFloats(expected, z, tolerance, op + ", run " + run);
                assertFloats(seed, ref, 0.0f, op + ": out-of-place scatter must not modify the input");
            }
        }
    }

    @Test
    @DisplayName("scatter_max / scatter_min: NaN follows MaxPairwise/MinPairwise (z > u ? z : u) in row order")
    public void testScatterMaxMinNaN() {
        int[] rowTargets = {1, 1, 0, 1};
        float nan = Float.NaN;
        float[] seed = {0.5f, nan, -2.0f, 3.0f, 1.0f, nan};
        float[] updates = {
                1.0f, 2.0f, nan,
                nan, -1.0f, 4.0f,
                -3.0f, nan, 0.25f,
                2.5f, -0.5f, 7.0f};
        for (String op : new String[]{"scatter_max", "scatter_min"}) {
            float[] expected = applyChain(op, seed, rowTargets, updates, 3);
            INDArray z = Nd4j.valueArrayOf(new long[]{2, 3}, -7.0, DataType.FLOAT);
            Nd4j.exec(DynamicCustomOp.builder(op)
                    .addInputs(Nd4j.create(seed, new long[]{2, 3}, DataType.FLOAT),
                            Nd4j.createFromArray(rowTargets),
                            Nd4j.create(updates, new long[]{rowTargets.length, 3}, DataType.FLOAT))
                    .addOutputs(z)
                    .build());
            assertFloats(expected, z, 0.0f, op);
        }
    }

    @Test
    @DisplayName("scatter_add..scatter_upd: empty indices make a separate output equal to the input")
    public void testScatterFamilyEmptyIndicesSeedTheOutput() {
        INDArray ref = Nd4j.createFromArray(new float[][]{{1, 2, 3}, {4, 5, 6}});
        for (String op : SCATTER_OPS) {
            INDArray z = Nd4j.valueArrayOf(new long[]{2, 3}, -7.0, DataType.FLOAT);
            Nd4j.exec(DynamicCustomOp.builder(op)
                    .addInputs(ref, Nd4j.create(DataType.INT, 0), Nd4j.create(DataType.FLOAT, 0, 3))
                    .addOutputs(z)
                    .build());
            assertEquals(ref, z, op + ": separate output");
        }
    }

    // ── scatter_update (deprecated IArg form) ───────────────────────────────

    private static final String[] SCATTER_UPDATE_OPS = {"add", "sub", "mul", "div", "rsub", "rdiv", "assign"};

    /** scatter_update over row sub-arrays (TAD dimension 1) into a fresh output. */
    private static INDArray scatterUpdateRows(INDArray operand, INDArray updates, int opCode, int[] indices) {
        long[] iArgs = new long[4 + indices.length];
        iArgs[0] = opCode;
        iArgs[1] = 1;
        iArgs[2] = 1;
        iArgs[3] = indices.length;
        for (int i = 0; i < indices.length; i++) {
            iArgs[4 + i] = indices[i];
        }
        INDArray z = Nd4j.valueArrayOf(operand.shape(), -7.0, operand.dataType());
        Nd4j.exec(DynamicCustomOp.builder("scatter_update")
                .addInputs(operand, updates)
                .addOutputs(z)
                .addIntegerArguments(iArgs)
                .build());
        return z;
    }

    @Test
    @DisplayName("scatter_update: every op code applies duplicate indices in index order; the operand is untouched")
    public void testScatterUpdateEveryOpCodeInIndexOrder() {
        int[] indices = {1, 3, 1, 0, 1};
        float[] seed = new float[12];
        for (int i = 0; i < seed.length; i++) {
            seed[i] = 0.75f + 0.11f * Math.floorMod(i * 5, 13);
        }
        float[] updates = new float[indices.length * 3];
        for (int i = 0; i < updates.length; i++) {
            updates[i] = 0.5f + 0.07f * Math.floorMod(i * 7 + 2, 17);
        }
        for (int opCode = 0; opCode < SCATTER_UPDATE_OPS.length; opCode++) {
            String op = SCATTER_UPDATE_OPS[opCode];
            float tolerance = op.endsWith("div") ? 2.0e-6f : 0.0f;
            float[] expected = applyChain(op, seed, indices, updates, 3);
            INDArray operand = Nd4j.create(seed, new long[]{4, 3}, DataType.FLOAT);
            INDArray z = scatterUpdateRows(operand,
                    Nd4j.create(updates, new long[]{indices.length, 3}, DataType.FLOAT), opCode, indices);
            assertFloats(expected, z, tolerance, "scatter_update " + op);
            assertFloats(seed, operand, 0.0f, "scatter_update " + op + ": the operand must not be modified");
        }
        // An unknown op code leaves the seed (the operand) in the output.
        INDArray operand = Nd4j.create(seed, new long[]{4, 3}, DataType.FLOAT);
        assertFloats(seed, scatterUpdateRows(operand,
                Nd4j.create(updates, new long[]{indices.length, 3}, DataType.FLOAT), 9, indices), 0.0f,
                "scatter_update unknown op code");
    }

    @Test
    @DisplayName("scatter_update: 10k duplicate indices give the same bits on every run (no race)")
    public void testScatterUpdateDuplicateIndicesAreDeterministic() {
        int rows = 10_000;
        int targets = 4;
        int slice = 8;
        int[] indices = new int[rows];
        for (int u = 0; u < rows; u++) {
            indices[u] = Math.floorMod(u * 31 + u / 7, targets);
        }
        double[] seedValues = foldValues(targets * slice, 8);
        float[] seed = new float[seedValues.length];
        for (int i = 0; i < seed.length; i++) {
            seed[i] = (float) seedValues[i];
        }
        double[] updateValues = foldValues(rows * slice, 9);
        float[] updates = new float[rows * slice];
        for (int i = 0; i < updates.length; i++) {
            updates[i] = (float) updateValues[i];
        }
        INDArray updatesArray = Nd4j.create(updates, new long[]{rows, slice}, DataType.FLOAT);
        for (int opCode : new int[]{0, 4, 6}) {
            String op = SCATTER_UPDATE_OPS[opCode];
            float[] expected = applyChain(op, seed, indices, updates, slice);
            for (int run = 0; run < DETERMINISM_RUNS; run++) {
                INDArray z = scatterUpdateRows(Nd4j.create(seed, new long[]{targets, slice}, DataType.FLOAT),
                        updatesArray, opCode, indices);
                assertFloats(expected, z, 0.0f, "scatter_update " + op + ", run " + run);
            }
        }
    }
}
