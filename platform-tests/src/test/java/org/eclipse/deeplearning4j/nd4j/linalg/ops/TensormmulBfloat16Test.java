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

import org.junit.jupiter.api.Test;
import org.nd4j.linalg.BaseNd4jTestWithBackends;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.factory.Nd4j;

import java.util.ArrayList;
import java.util.List;

import static org.junit.jupiter.api.Assertions.fail;

/**
 * tensormmul and tensormmul_bp compute BFLOAT16: both reach MmulHelper::mmul, whose generic kernels are instantiated
 * over SD_NUMERIC_TYPES (BFLOAT16 included) and whose CUDA path has cublasGemmEx's CUDA_R_16BF. moe_expert_ffn, which
 * admits every floating type, calls tensormmul, so a BFLOAT16 moe_expert_ffn used to fail on tensormmul's descriptor.
 *
 * <p>The operands are small integers, so every product and every partial sum (at most 12 terms of at most 9) is an
 * integer below 256: exact in BFLOAT16's 8-bit significand and in FLOAT32 alike, in any summation order. The BFLOAT16
 * results must therefore equal the FLOAT32 oracle's bit for bit.
 */
public class TensormmulBfloat16Test extends BaseNd4jTestWithBackends {

    // [2, 3, 4] x [3, 4, 5] contracting A's axes {1, 2} with B's {0, 1}: C is [2, 5], K = 12.
    private static final long[] AXES = {2, 1, 2, 2, 0, 1};

    @Override
    public char ordering() {
        return 'c';
    }

    private static INDArray integers(long seed, long... shape) {
        long n = 1;
        for (long d : shape) n *= d;
        double[] values = new double[(int) n];
        for (int i = 0; i < values.length; i++) values[i] = ((i * 5 + seed) % 7) - 3;
        return Nd4j.createFromArray(values).reshape(shape);
    }

    private static INDArray[] exec(String op, INDArray... inputs) {
        DynamicCustomOp call = DynamicCustomOp.builder(op).addInputs(inputs).addIntegerArguments(AXES).build();
        return Nd4j.exec(call);
    }

    private static void assertSameValues(String cell, INDArray expected, INDArray actual, DataType type,
                                         List<String> failures) {
        if (actual.dataType() != type) {
            failures.add(cell + ": written at " + actual.dataType() + ", expected " + type);
            return;
        }
        double[] e = expected.castTo(type).castTo(DataType.DOUBLE).dup('c').data().asDouble();
        double[] a = actual.castTo(DataType.DOUBLE).dup('c').data().asDouble();
        for (int i = 0; i < e.length; i++) {
            if (Double.doubleToLongBits(e[i]) != Double.doubleToLongBits(a[i])) {
                failures.add(cell + " [" + i + "]: " + a[i] + ", the FLOAT oracle gives " + e[i]);
                return;
            }
        }
    }

    @Test
    public void forwardMatchesTheFloatOracle() {
        List<String> failures = new ArrayList<>();
        INDArray a = integers(1, 2, 3, 4);
        INDArray b = integers(4, 3, 4, 5);
        INDArray oracle = exec("tensormmul", a.castTo(DataType.FLOAT), b.castTo(DataType.FLOAT))[0];
        try {
            INDArray bf16 = exec("tensormmul", a.castTo(DataType.BFLOAT16), b.castTo(DataType.BFLOAT16))[0];
            assertSameValues("BFLOAT16 x BFLOAT16", oracle, bf16, DataType.BFLOAT16, failures);
        } catch (RuntimeException e) {
            failures.add("BFLOAT16 x BFLOAT16 refused: " + e.getMessage());
        }
        try {
            // A mixed call computes in the pairwise result type, FLOAT32.
            INDArray mixed = exec("tensormmul", a.castTo(DataType.BFLOAT16), b.castTo(DataType.FLOAT))[0];
            assertSameValues("BFLOAT16 x FLOAT", oracle, mixed, DataType.FLOAT, failures);
        } catch (RuntimeException e) {
            failures.add("BFLOAT16 x FLOAT refused: " + e.getMessage());
        }
        if (!failures.isEmpty()) fail(String.join("\n", failures));
    }

    @Test
    public void backwardMatchesTheFloatOracle() {
        List<String> failures = new ArrayList<>();
        INDArray a = integers(1, 2, 3, 4);
        INDArray b = integers(4, 3, 4, 5);
        INDArray dC = integers(2, 2, 5);
        INDArray c = exec("tensormmul", a.castTo(DataType.FLOAT), b.castTo(DataType.FLOAT))[0];
        INDArray[] oracle = exec("tensormmul_bp", a.castTo(DataType.FLOAT), b.castTo(DataType.FLOAT), c,
                dC.castTo(DataType.FLOAT));
        try {
            INDArray[] bf16 = exec("tensormmul_bp", a.castTo(DataType.BFLOAT16), b.castTo(DataType.BFLOAT16),
                    c.castTo(DataType.BFLOAT16), dC.castTo(DataType.BFLOAT16));
            assertSameValues("tensormmul_bp dA", oracle[0], bf16[0], DataType.BFLOAT16, failures);
            assertSameValues("tensormmul_bp dB", oracle[1], bf16[1], DataType.BFLOAT16, failures);
        } catch (RuntimeException e) {
            failures.add("tensormmul_bp BFLOAT16 refused: " + e.getMessage());
        }
        if (!failures.isEmpty()) fail(String.join("\n", failures));
    }
}
