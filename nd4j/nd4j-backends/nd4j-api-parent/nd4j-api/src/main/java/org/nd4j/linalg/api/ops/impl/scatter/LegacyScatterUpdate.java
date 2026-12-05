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

package org.nd4j.linalg.api.ops.impl.scatter;

import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;

import java.util.Collections;
import java.util.List;

/**
 * The legacy {@code scatter_update} op - distinct from {@link ScatterUpdate}, whose native op is {@code scatter_upd}.
 * The native op itself documents it as superseded ("DO NOT USE. USE scatter_upd instead.") but it is kept for tests
 * that exercise its own TAD-dimension launch path, which differs from {@code scatter_upd}'s.
 *
 * <p>IArgs convention (native {@code ops/declarable/generic/transforms/scatter_update.cpp}):
 * {@code [updateOp, numDims, dims..., numIndices, indices...]}. Update applies in place to {@code operand}.
 *
 * @see ScatterUpdate
 */
public class LegacyScatterUpdate extends DynamicCustomOp {

    public LegacyScatterUpdate() {
    }

    /**
     * @param operand  the array updated in place (also the sole output)
     * @param updates  the update values, one TAD per applied index
     * @param updateOp 0-add, 1-sub, 2-mul, 3-div, 4-rsub, 5-rdiv, 6-assign
     * @param dims     the TAD dimensions of {@code operand} (and {@code updates}) the update is scattered over
     * @param indices  the operand TAD index each successive update TAD applies to, in order
     */
    public LegacyScatterUpdate(INDArray operand, INDArray updates, int updateOp, int[] dims, long[] indices) {
        super(new INDArray[]{operand, updates}, new INDArray[]{operand});
        addScatterArgs(updateOp, dims, indices);
    }

    /**
     * Out-of-place form: the native op copies {@code operand} into its output when not in place, then scatters the
     * updates into that output, so the result is the same as the in-place form applied to a copy of {@code operand}.
     */
    public LegacyScatterUpdate(SameDiff sameDiff, SDVariable operand, SDVariable updates, int updateOp, int[] dims,
                               long[] indices) {
        super(sameDiff, new SDVariable[]{operand, updates});
        addScatterArgs(updateOp, dims, indices);
    }

    private void addScatterArgs(int updateOp, int[] dims, long[] indices) {
        addIArgument(updateOp);
        addIArgument(dims.length);
        addIArgument(dims);
        addIArgument(indices.length);
        addIArgument(indices);
    }

    @Override
    public String opName() {
        return "scatter_update";
    }

    @Override
    public List<DataType> calculateOutputDataTypes(List<DataType> inputDataTypes) {
        // The output is operand itself (in place) or a copy of operand with the updates scattered in.
        return Collections.singletonList(inputDataTypes.get(0));
    }
}
