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

package org.nd4j.linalg.api.ops.impl.shape.tensorops;

import org.nd4j.autodiff.functions.DifferentialFunction;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.common.base.Preconditions;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.factory.Nd4j;

import java.util.ArrayList;
import java.util.Collections;
import java.util.List;

/**
 * Wraps the native "pick_list" op (libnd4j ops/declarable/generic/list/pick_list.cpp).
 * Selects a set of already-written indices out of an existing NDArrayList and
 * materializes them as a single, real NDArray (NDArrayList::pick(), via
 * DeclarableListOp::setupResult -- unlike unstack_list/clone_list, this op's
 * output is a plain tensor, not a list). The indices are either a second,
 * integer-typed SDVariable input or int IArguments; the native body requires one
 * of the two.
 */
public class PickList extends BaseTensorOp {

    public PickList(String name, SameDiff sameDiff, SDVariable[] args){
        super(name, sameDiff, args);
    }
    public PickList(SameDiff sameDiff, SDVariable[] args){
        super(null, sameDiff, args);
    }

    public PickList(){}

    /** Pick {@code indices} out of {@code list}, indices given as an integer-vector SDVariable. */
    public PickList(SameDiff sd, SDVariable list, SDVariable indices) {
        this(sd, new SDVariable[]{list, indices});
    }

    /** Pick {@code indices} out of {@code list}, indices given as literal ints. */
    public PickList(SameDiff sd, SDVariable list, int... indices) {
        this(sd, new SDVariable[]{list});
        for (int idx : indices) {
            addIArgument(idx);
        }
    }

    @Override
    public String opName() {
        return "pick_list";
    }

    @Override
    public List<DataType> calculateOutputDataTypes(List<DataType> inputDataType) {
        //Same output type as the list's elements, same convention as gather_list
        //(TensorArrayGather). Resolved via resolveListElementDataType (not a shallow
        //instanceof-TensorArray check) because input 0 is frequently a chained
        //TensorArrayWrite/TensorArrayScatter/TensorArraySplit output or an
        //UnstackList-created list rather than a bare TensorArray.
        SDVariable tArr = arg(0);
        DataType dt = BaseTensorOp.resolveListElementDataType(sameDiff, tArr);
        if (dt != null) {
            return Collections.singletonList(dt);
        }
        return Collections.singletonList(inputDataType.isEmpty() ? DataType.FLOAT : inputDataType.get(0));
    }

    /**
     * pick_list's gradient: the same algebra as gather_list's specific-indices case
     * (gather_list#doDiff) - pick selects indices out of an existing list and
     * materializes them as a single tensor, so its gradient scatters the incoming
     * gradient back into the shared gradient list (see
     * {@link BaseTensorOp#gradTensorArray}) at those same indices. Indices supplied as
     * int IArguments (rather than an SDVariable input) are materialized as a constant
     * so this reuses the same TensorArrayScatter-based machinery either way.
     */
    @Override
    public List<SDVariable> doDiff(List<SDVariable> f1) {
        SDVariable gradOut = f1.get(0);
        SDVariable listVar = arg(0);
        boolean indicesIsArg = args().length > 1;
        SDVariable indicesVar = indicesIsArg ? arg(1) : sameDiff.constant(Nd4j.createFromArray(iArgs()));
        BaseTensorOp root = BaseTensorOp.resolveListRoot(sameDiff, listVar);
        Preconditions.checkState(root != null, "PickList gradient: could not resolve list root for %s", listVar.name());
        SDVariable gradFlowIn = root.gradFlow(gradOut.dataType());
        SDVariable gradTaOut = new TensorArrayScatter(sameDiff,
                new SDVariable[]{gradFlowIn, indicesVar, gradOut}).outputVariable();
        root.setGradFlow(gradTaOut);
        List<SDVariable> grads = new ArrayList<>(args().length);
        grads.add(gradTaOut);
        if (indicesIsArg) {
            grads.add(sameDiff.zerosLike(indicesVar));
        }
        return grads;
    }
}
