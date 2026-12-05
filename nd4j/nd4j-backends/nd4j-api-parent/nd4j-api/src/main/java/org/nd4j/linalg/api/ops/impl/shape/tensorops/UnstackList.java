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

import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.common.base.Preconditions;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.factory.Nd4j;

import java.util.ArrayList;
import java.util.Collections;
import java.util.List;

/**
 * Wraps the native "unstack_list" op (libnd4j ops/declarable/generic/list/unstack_list.cpp).
 * Splits a tensor along {@code axis} into an NDArrayList: either a brand new list
 * (one input -- the tensor) or an existing one (two inputs -- the list, then the
 * tensor), matching unstack_list's INPUT_LIST(0)-optional native body. The axis is
 * always read as the op's first integer argument (INT_ARG(0)) regardless of how
 * many inputs are given.
 */
public class UnstackList extends BaseTensorOp {

    public UnstackList(String name, SameDiff sameDiff, SDVariable[] args){
        super(name, sameDiff, args);
    }
    public UnstackList(SameDiff sameDiff, SDVariable[] args){
        super(null, sameDiff, args);
    }

    public UnstackList(){}

    /** Unstack {@code input} along {@code axis} into a brand new list. */
    public UnstackList(SameDiff sd, SDVariable input, int axis) {
        this(sd, new SDVariable[]{input});
        addIArgument(axis);
    }

    /** Unstack {@code input} along {@code axis} into the existing {@code list}. */
    public UnstackList(SameDiff sd, SDVariable list, SDVariable input, int axis) {
        this(sd, new SDVariable[]{list, input});
        addIArgument(axis);
    }

    @Override
    public String opName() {
        return "unstack_list";
    }

    @Override
    public List<DataType> calculateOutputDataTypes(List<DataType> inputDataType) {
        //Dummy float variable -- the real output is a list, same convention as
        //scatter_list/split_list (TensorArrayScatter/TensorArraySplit)
        return Collections.singletonList(DataType.FLOAT);
    }

    /**
     * unstack_list's gradient: the inverse of an unstack is a stack along the SAME
     * axis - built here as a TensorArrayGather(indices=[-1, axis]) against the shared
     * gradient list (see {@link BaseTensorOp#gradTensorArray}), using the 2-element
     * "[-1, axis]" extension of TensorArrayGather's execution-time "all" handling (see
     * InferenceSession#getOutputsHelperTensorArrayOps) to stack along an arbitrary axis
     * rather than the implicit axis-0 default. In the 1-arg ("brand new list") form,
     * this op is itself the list's root, so f1.get(0) (whatever was registered as its
     * own output's gradient) already IS the accumulated gradient list to read back. In
     * the 2-arg ("existing list") form, this op mutates a list owned elsewhere, so the
     * gradient is read from - and the pass-through contribution for the list argument
     * is - that root's shared gradFlow, mirroring TensorArrayScatter#doDiff.
     */
    @Override
    public List<SDVariable> doDiff(List<SDVariable> f1) {
        long[] iargs = iArgs();
        int axis = iargs.length > 0 ? (int) iargs[0] : 0;
        SDVariable allIndex = sameDiff.constant(Nd4j.createFromArray(-1, axis));
        if (args().length == 1) {
            SDVariable gradFlowIn = f1.get(0);
            SDVariable gradInput = new TensorArrayGather(sameDiff,
                    new SDVariable[]{gradFlowIn, allIndex}).outputVariable();
            return Collections.singletonList(gradInput);
        } else {
            SDVariable listVar = arg(0);
            SDVariable inputVar = arg(1);
            BaseTensorOp root = BaseTensorOp.resolveListRoot(sameDiff, listVar);
            Preconditions.checkState(root != null, "UnstackList gradient: could not resolve list root for %s", listVar.name());
            SDVariable gradFlowIn = root.gradFlow(inputVar.dataType());
            SDVariable gradInput = new TensorArrayGather(sameDiff,
                    new SDVariable[]{gradFlowIn, allIndex}).outputVariable();
            List<SDVariable> grads = new ArrayList<>(2);
            grads.add(gradFlowIn);
            grads.add(gradInput);
            return grads;
        }
    }
}
