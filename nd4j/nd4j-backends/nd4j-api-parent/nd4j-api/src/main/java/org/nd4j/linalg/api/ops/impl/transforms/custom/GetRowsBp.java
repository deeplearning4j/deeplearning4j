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

import lombok.NoArgsConstructor;
import lombok.NonNull;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.api.ops.impl.shape.Gather;

import java.util.Arrays;
import java.util.Collections;
import java.util.List;

/**
 * Typed gradient op for the native {@code get_rows_bp} op
 * (libnd4j/include/ops/declarable/generic/nn/llm_compat_ops.cpp:
 * {@code CUSTOM_OP_IMPL(get_rows_bp, 2, 1, false, 0, 1)}). Scatter-adds
 * {@code gradOutput} rows back into a {@code [numRows, D]} weight gradient at the
 * positions given by {@code indices}, accumulating (not overwriting) duplicate indices
 * ({@code helpers::scatter(..., pairwise::Add, indices, gradOutput, gradWeights, true)}).
 *
 * <p>{@code get_rows} itself is a synonym for {@code gather}
 * ({@code DECLARE_SYN(get_rows, gather)}, transforms/gather.cpp) and {@code gather}'s own
 * backward is {@code gather_bp}, not this op; this op is instead the real target of the
 * {@code embedding_lookup_bp} synonym ({@code DECLARE_SYN(embedding_lookup_bp, get_rows_bp)},
 * llm_norm_moe_ops.cpp). It previously had no SameDiff-graph Java entry point at all
 * (confirmed: no caller anywhere in {@code nd4j} outside the op-def resource catalog). This
 * class exists so the op can be exercised directly as a graph node -- e.g. for
 * lane-coverage/parity testing -- without resorting to
 * {@code DynamicCustomOp.builder("get_rows_bp")}.
 */
@NoArgsConstructor
public class GetRowsBp extends DynamicCustomOp {

    /**
     * @param gradOutput gradient at the gathered output, rank 2 {@code [N, D]}
     * @param indices    row indices gathered by the forward op, rank 1 {@code [N]}, integer type
     * @param numRows    number of rows in the original (ungathered) weight table
     */
    public GetRowsBp(@NonNull SameDiff sameDiff, @NonNull SDVariable gradOutput, @NonNull SDVariable indices,
                      long numRows) {
        super("get_rows_bp", sameDiff, new SDVariable[]{gradOutput, indices});
        addIArgument(numRows);
    }

    @Override
    public String opName() {
        return "get_rows_bp";
    }

    @Override
    public List<DataType> calculateOutputDataTypes(List<DataType> inputDataTypes) {
        return Collections.singletonList(inputDataTypes.get(0));
    }

    /**
     * get_rows_bp(gradOutput, indices) = scatter_add(indices, gradOutput) into a
     * {@code [numRows, D]} buffer. Linear in gradOutput, so its own gradient given upstream
     * dZ (shape {@code [numRows, D]}) is the adjoint of scatter-add, which is gather: pick
     * dZ's rows back out at {@code indices}, giving the {@code [N, D]} shape of gradOutput.
     * indices is an integer index array, not differentiable.
     */
    @Override
    public List<SDVariable> doDiff(List<SDVariable> f1) {
        SDVariable indices = arg(1);
        SDVariable dZ = f1.get(0);
        SDVariable dLdGradOutput = new Gather(sameDiff, dZ, indices, 0).outputVariable();
        SDVariable dLdIndices = sameDiff.zerosLike(indices);
        return Arrays.asList(dLdGradOutput, dLdIndices);
    }
}
