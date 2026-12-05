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
package org.eclipse.deeplearning4j.nd4j.linalg.mixed;

import org.junit.jupiter.api.Tag;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.common.tests.tags.NativeTag;
import org.nd4j.common.tests.tags.TagNames;
import org.nd4j.linalg.BaseNd4jTestWithBackends;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.factory.Nd4jBackend;

import java.util.Arrays;

import static org.junit.jupiter.api.Assertions.assertEquals;

/**
 * Uniform-dtype integer GEMM (matmul with a == b == z, neither operand real) now accumulates in
 * {@code simdOps::AggregateType<T>::type} (libnd4j/include/ops/op_types.h:228-251: INT8/INT16 -&gt;
 * INT32, UINT8/UINT16 -&gt; UINT32) inside {@code usualGemm} (helpers/cpu/MmulHelper.cpp:115,
 * helpers/cuda/MmulHelper.cu:1124 and its 9 other {@code AggregateType<T3>}/{@code <Z>} call sites) and
 * {@code matmulSerialElement} (ops/declarable/helpers/matmul.h:100), instead of the pre-widening
 * primary template's identity (storage-width) accumulator.
 *
 * <p>Unlike the pooling average/pnorm accumulators this does NOT produce a numerically different
 * final result for the one scalar combination the SameDiff default path (and this test) exercises
 * (alpha == 1, beta == 0): a K-term dot product is a pure {@code +}/{@code *} expression over
 * {@code Z}'s storage type, and integer addition/multiplication modulo 2^n is a ring homomorphism --
 * truncating to the storage width after every term (the old identity accumulator, which relies on
 * signed-overflow UB for INT8/INT16 that compilers typically implement as wraparound) and truncating
 * once at the end (the new widened accumulator, which hits no overflow at all for any K small enough
 * to fit the wider type) are mathematically guaranteed to agree on the final truncated value. This
 * test therefore locks in the CORRECT, UB-free, "accumulate wide, round once" contract (the same
 * contract {@code PoolingAccumulatorWidthTest} enforces for pooling), not a before/after divergence --
 * no hand-computed expected value can be constructed that the pre-widening identity accumulator gets
 * wrong for this reachable scalar combination, and this class's companion report documents why no
 * such case exists for mergeavg (ALL_FLOATS-only: generic/transforms/merge_avg.cpp:57,
 * helpers/cpu/merge.cpp:314 BUILD_SINGLE_SELECTOR(..., SD_FLOAT_TYPES)) or for a non-modular
 * {@code reduce_same} finalize (Sum/Prod/Max/Min, ops.h:2557-2568, are the only
 * {@code DECLARE_REDUCE_OP} users and are all modular-add/modular-multiply/comparison-only).
 *
 * <p>The row this does matter for is the KernelSpec contract describing the accumulator to every
 * compiled lane (graph/kernelspec/MatmulContract.cpp's {@code gemmAccumulator}, which still returns
 * the pre-widening identity type for a uniform integer product): a lane that sizes a scratch
 * register/buffer or validates a scalar bound from that stale contract can disagree with native even
 * though native's own value is unaffected here -- see the itemized report for the exact proposed
 * fix, which this task's ownership rules block this round.
 */
@NativeTag
@Tag(TagNames.CUSTOM_FUNCTIONALITY)
public class AggregateTypeIntegerWidthParityTest extends BaseNd4jTestWithBackends {

    private static double roundOnce(DataType type, double value) {
        return Nd4j.scalar(type, value).getDouble(0);
    }

    private static INDArray rowOf(DataType type, double value, int k) {
        double[] data = new double[k];
        Arrays.fill(data, value);
        return Nd4j.createFromArray(data).castTo(type).reshape(1, k);
    }

    private static INDArray colOf(DataType type, double value, int k) {
        double[] data = new double[k];
        Arrays.fill(data, value);
        return Nd4j.createFromArray(data).castTo(type).reshape(k, 1);
    }

    /** True sum 4*(10*10) = 400 overflows INT8 (max 127); wraps once to -112. */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testInt8UniformMatmulAccumulatesWideRoundsOnce(Nd4jBackend backend) {
        INDArray a = rowOf(DataType.INT8, 10.0, 4);
        INDArray b = colOf(DataType.INT8, 10.0, 4);
        INDArray out = Nd4j.create(DataType.INT8, 1, 1);
        a.mmul(b, out);
        double expected = roundOnce(DataType.INT8, 400.0);
        assertEquals(expected, out.getDouble(0), 0.0,
                "INT8 uniform matmul: K=4 dot-product sum 400 must wrap exactly once to storage width");
    }

    /** True sum 4*(10*10) = 400 overflows UINT8 (max 255); wraps once to 144. */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testUint8UniformMatmulAccumulatesWideRoundsOnce(Nd4jBackend backend) {
        INDArray a = rowOf(DataType.UINT8, 10.0, 4);
        INDArray b = colOf(DataType.UINT8, 10.0, 4);
        INDArray out = Nd4j.create(DataType.UINT8, 1, 1);
        a.mmul(b, out);
        double expected = roundOnce(DataType.UINT8, 400.0);
        assertEquals(expected, out.getDouble(0), 0.0,
                "UINT8 uniform matmul: K=4 dot-product sum 400 must wrap exactly once to storage width");
    }

    /** True sum 4*(100*100) = 40000 overflows INT16 (max 32767); wraps once to -25536. */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testInt16UniformMatmulAccumulatesWideRoundsOnce(Nd4jBackend backend) {
        INDArray a = rowOf(DataType.INT16, 100.0, 4);
        INDArray b = colOf(DataType.INT16, 100.0, 4);
        INDArray out = Nd4j.create(DataType.INT16, 1, 1);
        a.mmul(b, out);
        double expected = roundOnce(DataType.INT16, 40000.0);
        assertEquals(expected, out.getDouble(0), 0.0,
                "INT16 uniform matmul: K=4 dot-product sum 40000 must wrap exactly once to storage width");
    }

    /** True sum 4*(200*200) = 160000 overflows UINT16 (max 65535); wraps once to 28928. */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testUint16UniformMatmulAccumulatesWideRoundsOnce(Nd4jBackend backend) {
        INDArray a = rowOf(DataType.UINT16, 200.0, 4);
        INDArray b = colOf(DataType.UINT16, 200.0, 4);
        INDArray out = Nd4j.create(DataType.UINT16, 1, 1);
        a.mmul(b, out);
        double expected = roundOnce(DataType.UINT16, 160000.0);
        assertEquals(expected, out.getDouble(0), 0.0,
                "UINT16 uniform matmul: K=4 dot-product sum 160000 must wrap exactly once to storage width");
    }
}
