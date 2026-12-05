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

package org.eclipse.deeplearning4j.nd4j.linalg.broadcast;

import org.junit.jupiter.api.Tag;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.common.tests.tags.NativeTag;
import org.nd4j.common.tests.tags.TagNames;
import org.nd4j.linalg.BaseNd4jTestWithBackends;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.impl.broadcast.BroadcastTo;
import org.nd4j.linalg.api.ops.impl.shape.Tile;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.factory.Nd4jBackend;
import org.nd4j.linalg.indexing.NDArrayIndex;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;

/**
 * Regression/parity test for the tile and broadcast_to kernels (CPU: array/cpu/NDArray.cpp
 * NDArray::tile(NDArray&) / NDArray::tile(reps, target); CUDA: loops/cuda/specials/tileKernel.cu
 * tileKernel/tileKernelDouble + array/cuda/NDArray_tile.cu).
 *
 * <p>Bugs covered (see commit history / checkpoint for the full writeup):
 * <ol>
 *   <li>Rank alignment: when the input rank is lower than the output rank, the input must align
 *       to the TRAILING (rightmost) output dimensions (NumPy/ONNX Expand convention), not the
 *       leading ones. Exercised via {@code BroadcastTo} -&gt; {@code NDArray::tile(target)} with
 *       input rank &lt; output rank.</li>
 *   <li>Output indexing must honor the output array's own strides/order (not just use the linear
 *       index directly), including for non-contiguous 'c' views and 'f'-order targets. Exercised
 *       by constructing deliberately non-packed output targets below.</li>
 *   <li>Mixed source/target dtype: the source and target of a tile can have independent dtypes;
 *       the dispatch must select the (target, source) template pair, not reinterpret the source
 *       buffer as the target dtype. Exercised via {@code Tile(INDArray, INDArray, long[])} with a
 *       pre-allocated output of a different dtype than the input.</li>
 * </ol>
 *
 * <p>All "expected" values below are computed independently via explicit Java index arithmetic
 * (trailing-aligned modulo broadcast, mirroring shape::subArrayOffset's contract) against plain
 * element accessors on the un-tiled source array -- never by re-running tile/broadcast_to/Tile
 * itself. Comparisons are exact (raw buffer arrays via data().asXxx(), not epsilon-based).
 *
 * <p>Note on {@code NDArray::tile(reps, target)} with {@code reps.size() > rankOf()} (the
 * "padded leading 1s" case explicitly called out in the CPU fix): the only Java-reachable path to
 * this overload is the native {@code tile} custom op (ops/declarable/generic/transforms/tile.cpp),
 * whose own CUSTOM_OP_IMPL/DECLARE_SHAPE_FN both hard-require {@code reps.size() == inRank} and
 * throw otherwise -- so that specific padding path cannot be driven from Java/platform-tests.
 * After the fix, {@code tile(reps, target)} and {@code tile(target)} both delegate to the same
 * {@code tileAssignLoop_<TargetT,SourceT>} helper (CPU) / {@code tileKernel(Double)} (CUDA), whose
 * trailing-aligned geometry is exactly what the padding case would exercise -- so the rank &lt;
 * rank broadcast coverage below (via {@code BroadcastTo}, which calls {@code tile(target)} with
 * input rank &lt; output rank) is the equivalent regression coverage for that code path.
 */
@NativeTag
@Tag(TagNames.NDARRAY_INDEXING)
public class TileBroadcastKernelParityTest extends BaseNd4jTestWithBackends {

    private static final DataType[] ALL_DTYPES = {
            DataType.FLOAT, DataType.DOUBLE, DataType.FLOAT16, DataType.INT32, DataType.INT64
    };

    // ------------------------------------------------------------------
    // Input builders: fill with distinct sequential values (1, 2, 3, ...) in row-major
    // (C-order coordinate) enumeration, independent of the array's actual storage order.
    // ------------------------------------------------------------------

    private static INDArray seq1(DataType dtype, long d0) {
        INDArray arr = Nd4j.create(dtype, d0);
        double v = 1.0;
        for (long i = 0; i < d0; i++) {
            arr.putScalar(new long[]{i}, v);
            v += 1.0;
        }
        return arr;
    }

    private static INDArray seq2(DataType dtype, long d0, long d1) {
        INDArray arr = Nd4j.create(dtype, d0, d1);
        double v = 1.0;
        for (long i = 0; i < d0; i++) {
            for (long j = 0; j < d1; j++) {
                arr.putScalar(new long[]{i, j}, v);
                v += 1.0;
            }
        }
        return arr;
    }

    // ------------------------------------------------------------------
    // Independent expected-value computation: explicit trailing-aligned modulo broadcast,
    // reading only from the plain (un-tiled) source array via getDouble().
    // ------------------------------------------------------------------

    // NOTE: outDtype is passed explicitly (rather than inferred from input.dataType()) so the
    // mixed-dtype test cases below -- where the target dtype differs from the source dtype -- can
    // build the "expected" array in the dtype the kernel is actually required to produce. Values
    // are always read from the plain (un-tiled) source array via getDouble(), independent of its
    // own dtype.

    /** input shape [in0, in1] broadcasts (trailing-aligned) to [d0, d1, d2]. */
    private static INDArray expectedBroadcastRank2To3(DataType outDtype, INDArray input, long d0, long d1, long d2) {
        long in0 = input.size(0), in1 = input.size(1);
        INDArray expected = Nd4j.create(outDtype, d0, d1, d2);
        for (long o0 = 0; o0 < d0; o0++) {
            for (long o1 = 0; o1 < d1; o1++) {
                for (long o2 = 0; o2 < d2; o2++) {
                    double val = input.getDouble(o1 % in0, o2 % in1);
                    expected.putScalar(new long[]{o0, o1, o2}, val);
                }
            }
        }
        return expected;
    }

    /** input shape [in0] broadcasts (trailing-aligned) to [d0, d1, d2]. */
    private static INDArray expectedBroadcastRank1To3(DataType outDtype, INDArray input, long d0, long d1, long d2) {
        long in0 = input.size(0);
        INDArray expected = Nd4j.create(outDtype, d0, d1, d2);
        for (long o0 = 0; o0 < d0; o0++) {
            for (long o1 = 0; o1 < d1; o1++) {
                for (long o2 = 0; o2 < d2; o2++) {
                    double val = input.getDouble(o2 % in0);
                    expected.putScalar(new long[]{o0, o1, o2}, val);
                }
            }
        }
        return expected;
    }

    /** same-rank broadcast with size-1 dims, e.g. [1,6]->[5,6] or [4,1]->[4,6]. */
    private static INDArray expectedBroadcastRank2To2(DataType outDtype, INDArray input, long d0, long d1) {
        long in0 = input.size(0), in1 = input.size(1);
        INDArray expected = Nd4j.create(outDtype, d0, d1);
        for (long o0 = 0; o0 < d0; o0++) {
            for (long o1 = 0; o1 < d1; o1++) {
                double val = input.getDouble(o0 % in0, o1 % in1);
                expected.putScalar(new long[]{o0, o1}, val);
            }
        }
        return expected;
    }

    /** same-rank tile (no rank change): out[o0,o1] = input[o0 % in0, o1 % in1]. */
    private static INDArray expectedTileRank2(DataType outDtype, INDArray input, long d0, long d1) {
        return expectedBroadcastRank2To2(outDtype, input, d0, d1);
    }

    // ------------------------------------------------------------------
    // Exact comparison: dup both arrays to a fresh packed 'c' copy (pure data-movement, not
    // related to tile/broadcast) and compare raw typed buffers exactly.
    // ------------------------------------------------------------------

    private static void assertExact(INDArray expected, INDArray actual) {
        assertEquals(expected.dataType(), actual.dataType(), "dtype mismatch");
        assertArrayEquals(expected.shape(), actual.shape(), "shape mismatch");

        INDArray eC = expected.dup('c');
        INDArray aC = actual.dup('c');

        switch (expected.dataType()) {
            case DOUBLE:
                assertArrayEquals(eC.data().asDouble(), aC.data().asDouble(), 0.0);
                break;
            case FLOAT:
            case HALF:
                assertArrayEquals(eC.data().asFloat(), aC.data().asFloat(), 0.0f);
                break;
            case INT:
                assertArrayEquals(eC.data().asInt(), aC.data().asInt());
                break;
            case LONG:
                assertArrayEquals(eC.data().asLong(), aC.data().asLong());
                break;
            default:
                throw new IllegalStateException("Unsupported dtype in test: " + expected.dataType());
        }
    }

    // ------------------------------------------------------------------
    // Bug 1: rank-alignment (trailing, not leading) across all required dtypes.
    // ------------------------------------------------------------------

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testBroadcastTrailingAlignmentAllDtypes(Nd4jBackend backend) {
        for (DataType dtype : ALL_DTYPES) {
            // [4,6] -> [2,4,6]  (rankDiff = 1)
            {
                INDArray input = seq2(dtype, 4, 6);
                INDArray output = Nd4j.create(dtype, 2, 4, 6);
                Nd4j.exec(new BroadcastTo(input, new long[]{2, 4, 6}, output));
                assertExact(expectedBroadcastRank2To3(dtype, input, 2, 4, 6), output);
            }
            // [6] -> [3,4,6]  (rankDiff = 2)
            {
                INDArray input = seq1(dtype, 6);
                INDArray output = Nd4j.create(dtype, 3, 4, 6);
                Nd4j.exec(new BroadcastTo(input, new long[]{3, 4, 6}, output));
                assertExact(expectedBroadcastRank1To3(dtype, input, 3, 4, 6), output);
            }
            // [1,6] -> [5,6]  (same rank, size-1 leading dim)
            {
                INDArray input = seq2(dtype, 1, 6);
                INDArray output = Nd4j.create(dtype, 5, 6);
                Nd4j.exec(new BroadcastTo(input, new long[]{5, 6}, output));
                assertExact(expectedBroadcastRank2To2(dtype, input, 5, 6), output);
            }
            // [4,1] -> [4,6]  (same rank, size-1 trailing dim)
            {
                INDArray input = seq2(dtype, 4, 1);
                INDArray output = Nd4j.create(dtype, 4, 6);
                Nd4j.exec(new BroadcastTo(input, new long[]{4, 6}, output));
                assertExact(expectedBroadcastRank2To2(dtype, input, 4, 6), output);
            }
        }
    }

    // ------------------------------------------------------------------
    // Bugs 2/3: output-layout correctness (non-contiguous 'c' view, 'f'-order target) via the
    // tile(target) path (BroadcastTo -> NDArray::tile(target)), with a rank change so the
    // trailing-alignment math is simultaneously exercised.
    // ------------------------------------------------------------------

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testBroadcastOutputLayouts(Nd4jBackend backend) {
        // 'f'-order target: [4,6] -> [2,4,6]
        {
            INDArray input = seq2(DataType.FLOAT, 4, 6);
            INDArray output = Nd4j.create(DataType.FLOAT, 2, 4, 6).dup('f');
            Nd4j.exec(new BroadcastTo(input, new long[]{2, 4, 6}, output));
            assertExact(expectedBroadcastRank2To3(DataType.FLOAT, input, 2, 4, 6), output);
        }

        // Non-contiguous 'c' view target (stride-2 slice along the innermost dim):
        // [6] -> [3,4,6], written into a [3,4,6] view sliced out of a [3,4,12] buffer.
        {
            INDArray input = seq1(DataType.FLOAT, 6);
            // Zero explicitly: fresh allocations are not guaranteed to be zero-initialized, and the
            // "skipped positions stay untouched" check below depends on a known starting value.
            INDArray big = Nd4j.create(DataType.FLOAT, 3, 4, 12).assign(0);
            INDArray output = big.get(NDArrayIndex.all(), NDArrayIndex.all(), NDArrayIndex.interval(0, 2, 12));
            assertArrayEquals(new long[]{3, 4, 6}, output.shape());

            Nd4j.exec(new BroadcastTo(input, new long[]{3, 4, 6}, output));
            assertExact(expectedBroadcastRank1To3(DataType.FLOAT, input, 3, 4, 6), output);

            // The skipped (odd-index) positions in the backing buffer must remain untouched (0),
            // proving the kernel wrote through the view's strides rather than its linear index.
            INDArray skipped = big.get(NDArrayIndex.all(), NDArrayIndex.all(), NDArrayIndex.interval(1, 2, 12));
            INDArray zeros = Nd4j.create(DataType.FLOAT, 3, 4, 6).assign(0);
            assertExact(zeros, skipped);
        }
    }

    // ------------------------------------------------------------------
    // Same-rank regression sanity via the Tile op (NDArray::tile(reps, target), reps.size() ==
    // inRank -- the only Java-reachable contract for this overload).
    // ------------------------------------------------------------------

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testTileSameDtypeRegression(Nd4jBackend backend) {
        for (DataType dtype : ALL_DTYPES) {
            INDArray input = seq2(dtype, 4, 6);
            INDArray output = Nd4j.create(dtype, 8, 18);
            Nd4j.exec(new Tile(input, output, new long[]{2, 3}));
            assertExact(expectedTileRank2(dtype, input, 8, 18), output);
        }
    }

    // ------------------------------------------------------------------
    // Bug 4: mixed source/target dtype through NDArray::tile(reps, target), combined with
    // non-default output layouts (strided 'c' view / 'f'-order) to also cover bugs 2/3 on this
    // call site specifically.
    // ------------------------------------------------------------------

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testTileMixedDtypeAndOutputLayouts(Nd4jBackend backend) {
        // FLOAT source -> DOUBLE target, plain 'c' output.
        {
            INDArray input = seq2(DataType.FLOAT, 3, 4);
            INDArray output = Nd4j.create(DataType.DOUBLE, 6, 8);
            Nd4j.exec(new Tile(input, output, new long[]{2, 2}));
            assertExact(expectedTileRank2(DataType.DOUBLE, input, 6, 8), output);
        }

        // INT32 source -> FLOAT target, plain 'c' output.
        {
            INDArray input = seq2(DataType.INT32, 3, 4);
            INDArray output = Nd4j.create(DataType.FLOAT, 6, 8);
            Nd4j.exec(new Tile(input, output, new long[]{2, 2}));
            assertExact(expectedTileRank2(DataType.FLOAT, input, 6, 8), output);
        }

        // Same dtype, non-contiguous 'c' view target: [2,3] tiled by {2,2} -> [4,6], written into
        // a [4,6] view sliced (stride 2) out of a [4,12] buffer.
        {
            INDArray input = seq2(DataType.FLOAT, 2, 3);
            // Zero explicitly: fresh allocations are not guaranteed to be zero-initialized, and the
            // "skipped positions stay untouched" check below depends on a known starting value.
            INDArray big = Nd4j.create(DataType.FLOAT, 4, 12).assign(0);
            INDArray output = big.get(NDArrayIndex.all(), NDArrayIndex.interval(0, 2, 12));
            assertArrayEquals(new long[]{4, 6}, output.shape());

            Nd4j.exec(new Tile(input, output, new long[]{2, 2}));
            assertExact(expectedTileRank2(DataType.FLOAT, input, 4, 6), output);

            INDArray skipped = big.get(NDArrayIndex.all(), NDArrayIndex.interval(1, 2, 12));
            assertExact(Nd4j.create(DataType.FLOAT, 4, 6).assign(0), skipped);
        }

        // INT32 source -> FLOAT target, 'f'-order output: [2,3] tiled by {2,2} -> [4,6].
        {
            INDArray input = seq2(DataType.INT32, 2, 3);
            INDArray output = Nd4j.create(DataType.FLOAT, 4, 6).dup('f');
            Nd4j.exec(new Tile(input, output, new long[]{2, 2}));
            assertExact(expectedTileRank2(DataType.FLOAT, input, 4, 6), output);
        }
    }
}
