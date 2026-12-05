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

import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.common.tests.tags.NativeTag;
import org.nd4j.linalg.BaseNd4jTestWithBackends;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Environment;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.factory.Nd4jBackend;

import java.util.Arrays;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;

/**
 * A batched GEMM over mixed float storage computes in the one type that narrows no operand
 * ({@code ops::helpers::mixedGemmComputeType}: DOUBLE when an operand is DOUBLE, otherwise FLOAT)
 * and allocates its own result as {@code matmulOutputType} of both operands, on every path:
 * {@code mmulMxM}, {@code mmulMxV}, {@code dot}, the CUDA {@code mmulNxN} and the CPU
 * {@code mmulNxN}. The CPU {@code mmulNxN} used to cast B to A's type and allocate its result in
 * B's type, so FLOAT x DOUBLE computed in FLOAT and DOUBLE x FLOAT rounded its DOUBLE product
 * through a FLOAT result.
 *
 * <p>Same-rank rank-3/4 products take {@code mmulBatched} instead, so this drives the CPU
 * {@code mmulNxN} through its native caller that reaches it without a caller-provided result:
 * einsum keeps one axis per batch label ({@code helpers/impl/einsum.cpp}), so three batch labels
 * make a rank-5 {@code MmulHelper::mmul}. einsum's output takes its first operand's type, so the
 * expected value is the same contraction computed uniformly in the widened type and rounded once
 * to that output type. einsum is pinned to the native declarable for both calls, so both sides
 * run the same uniform native kernel on identical widened values and the comparison is bit-exact.
 */
@NativeTag
public class MixedDtypeBatchedGemmTest extends BaseNd4jTestWithBackends {

    private static final DataType[] FLOAT_TYPES = {DataType.HALF, DataType.BFLOAT16, DataType.FLOAT, DataType.DOUBLE};

    /** Three batch labels: a rank-5 GEMM [a, b, c, i, j] x [a, b, c, j, k]. */
    private static final String RANK5_EQUATION = "abcij,abcjk->abcik";

    /** ADR-0167 eager routing rule: einsum runs the native declarable, never a platform helper. */
    private static final String NATIVE_EINSUM = "declarable/einsum=native";

    public static Stream<Arguments> mixedPairs() {
        return configs().flatMap(backend -> Arrays.stream(FLOAT_TYPES)
                .flatMap(left -> Arrays.stream(FLOAT_TYPES)
                        .filter(right -> right != left)
                        .map(right -> Arguments.of(backend.get()[0], left, right))));
    }

    @ParameterizedTest
    @MethodSource("mixedPairs")
    public void rank5EinsumComputesInTheWidenedType(Nd4jBackend backend, DataType leftType, DataType rightType) {
        Nd4j.getRandom().setSeed(12345);
        INDArray left = Nd4j.rand(DataType.DOUBLE, 2, 3, 2, 4, 37).subi(0.5).castTo(leftType);
        INDArray right = Nd4j.rand(DataType.DOUBLE, 2, 3, 2, 37, 5).subi(0.5).castTo(rightType);
        DataType computeType = leftType == DataType.DOUBLE || rightType == DataType.DOUBLE
                ? DataType.DOUBLE : DataType.FLOAT;

        // Pin einsum to native for both calls: an eager platform helper may claim the uniform
        // reference contraction but not the mixed one (oneDNN's CONTRACT rows admit FLOAT x FLOAT,
        // not FLOAT x HALF), and two correct FLOAT accumulations in different orders differ in the
        // last ulp. Pinned, both sides run native MmulHelper::mmulNxN, the path under test.
        Environment env = Nd4j.getEnvironment();
        String previousOpHelperPriority = env.opHelperPriority();
        INDArray actual;
        INDArray expected;
        try {
            env.setOpHelperPriority(NATIVE_EINSUM);
            actual = Nd4j.linalg().einsum(new INDArray[]{left, right}, RANK5_EQUATION);
            expected = Nd4j.linalg()
                    .einsum(new INDArray[]{left.castTo(computeType), right.castTo(computeType)}, RANK5_EQUATION)
                    .castTo(leftType);
        } finally {
            env.setOpHelperPriority(previousOpHelperPriority == null ? "" : previousOpHelperPriority);
        }

        String what = leftType + " x " + rightType + " (" + RANK5_EQUATION + ") must compute in " + computeType
                + " and round once to einsum's output type " + leftType;
        assertEquals(leftType, actual.dataType(), what);
        assertArrayEquals(expected.shape(), actual.shape(), what);
        assertArrayEquals(expected.dup('c').data().asDouble(), actual.dup('c').data().asDouble(), 0.0, what);
    }

    @Override
    public char ordering() {
        return 'c';
    }
}
