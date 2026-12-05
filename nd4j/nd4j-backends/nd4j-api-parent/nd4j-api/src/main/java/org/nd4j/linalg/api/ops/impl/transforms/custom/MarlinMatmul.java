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

package org.nd4j.linalg.api.ops.impl.transforms.custom;

import lombok.Getter;
import lombok.NoArgsConstructor;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.common.base.Preconditions;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.api.ops.impl.transforms.custom.AwqMatmul;

import java.util.Collections;
import java.util.List;

/**
 * INT4 matrix multiplication with row-major nibble-packed weights (the {@code marlinGemm} helper's
 * implemented contract).
 * <p>
 * Multiplies by a weight W [K, N] stored as one unsigned 4-bit code per element, row-major along
 * (k, n): the byte at flat (k * N + n) / 2 of the packed weights [K, N / 2] holds the code of element
 * (k, n) in its low nibble when k * N + n is even and its high nibble when odd (N even). Each group of
 * groupSize input channels dequantizes by its per-output-channel scale, the zero point being the middle
 * of the code range, 8:
 * <pre>
 *   W[k, n] = (code(k, n) - 8) * scales[k / groupSize, n]
 *   output  = input @ W
 * </pre>
 * groupSize &lt;= 0 means one per-channel group. The scales hold the input's data type. On CUDA the
 * GEMM accumulates in FP32 (CUBLAS_COMPUTE_32F); the CPU reference computes in FLOAT32. The input, the
 * packed weights, the scales and the output must be dense row-major. The Marlin kernel's own
 * pre-permuted tile format is a different layout, served by ADR-0123's tensor-core mainloop instead.
 * <p>
 * Inputs:
 * <ul>
 *   <li>0: input (floating) [M, K] - activations, FLOAT32 or HALF</li>
 *   <li>1: weightPacked - one-byte integer codes [K, N / 2]</li>
 *   <li>2: scales (floating) [ceil(K / groupSize), N] of the input's data type</li>
 * </ul>
 * <p>
 * Integer arguments:
 * <ul>
 *   <li>0: groupSize (default -1: one per-channel group)</li>
 * </ul>
 * <p>
 * Output: [M, N] in the input's type
 *
 * @see AwqMatmul the sibling op for group-quantized weights with zero points
 */
@NoArgsConstructor
public class MarlinMatmul extends DynamicCustomOp {

    @Getter private int groupSize = -1;

    /**
     * SameDiff constructor (per-channel group by default).
     */
    public MarlinMatmul(SameDiff sameDiff, SDVariable input, SDVariable weightPacked, SDVariable scales) {
        this(sameDiff, input, weightPacked, scales, -1);
    }

    /**
     * Full SameDiff constructor.
     */
    public MarlinMatmul(SameDiff sameDiff, SDVariable input, SDVariable weightPacked, SDVariable scales,
                        int groupSize) {
        super(null, sameDiff, new SDVariable[]{input, weightPacked, scales}, false);
        configure(groupSize);
    }

    /**
     * INDArray constructor (per-channel group by default).
     */
    public MarlinMatmul(INDArray input, INDArray weightPacked, INDArray scales) {
        this(input, weightPacked, scales, -1);
    }

    /**
     * Full INDArray constructor.
     */
    public MarlinMatmul(INDArray input, INDArray weightPacked, INDArray scales, int groupSize) {
        super(new INDArray[]{input, weightPacked, scales}, null);
        configure(groupSize);
    }

    private void configure(int groupSize) {
        this.groupSize = groupSize;
        addIArgument((long) groupSize);
    }

    @Override
    public void configureFromArguments() {
        super.configureFromArguments();
        if (iArguments.size() > 0) this.groupSize = iArguments.get(0).intValue();
    }

    @Override
    public String opName() {
        return "marlin_matmul";
    }

    @Override
    public List<DataType> calculateOutputDataTypes(List<DataType> inputDataTypes) {
        Preconditions.checkState(inputDataTypes != null && inputDataTypes.size() == 3,
                "Expected exactly 3 input data types for marlin_matmul, got %s", inputDataTypes);
        return Collections.singletonList(inputDataTypes.get(0));
    }

    @Override
    public int getNumOutputs() {
        return 1;
    }
}
