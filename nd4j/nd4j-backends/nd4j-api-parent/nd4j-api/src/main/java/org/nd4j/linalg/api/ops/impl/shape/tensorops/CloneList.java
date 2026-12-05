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
import org.nd4j.linalg.api.buffer.DataType;

import java.util.Collections;
import java.util.List;

/**
 * Wraps the native "clone_list" op (libnd4j ops/declarable/generic/list/clone_list.cpp).
 * Produces a full, independent copy of an existing NDArrayList. The native op also
 * registers the legacy TensorFlow synonyms "TensorArrayIdentityV3"/"tensorarrayidentityv3"
 * (DECLARE_SYN in clone_list.cpp), carried through below via tensorflowNames().
 */
public class CloneList extends BaseTensorOp {

    public CloneList(String name, SameDiff sameDiff, SDVariable[] args){
        super(name, sameDiff, args);
    }
    public CloneList(SameDiff sameDiff, SDVariable[] args){
        super(null, sameDiff, args);
    }

    public CloneList(){}

    /** Clone the existing {@code list} into a brand new, independent list. */
    public CloneList(SameDiff sd, SDVariable list) {
        this(sd, new SDVariable[]{list});
    }

    @Override
    public String[] tensorflowNames() {
        return new String[]{"TensorArrayIdentityV3"};
    }

    @Override
    public String opName() {
        return "clone_list";
    }

    @Override
    public List<DataType> calculateOutputDataTypes(List<DataType> inputDataType) {
        //Dummy float variable -- the real output is a list, same convention as
        //scatter_list/split_list/delete_list
        return Collections.singletonList(DataType.FLOAT);
    }

    /**
     * clone_list is the identity on list contents (a full, independent copy) - per this
     * op family's documented gradient pairings, clone's gradient is identity too: the
     * accumulated gradient for the clone (f1.get(0)) passes straight through as the
     * gradient for the original list. CloneList is deliberately NOT a list root (see
     * {@link BaseTensorOp#resolveListRoot}): resolution continues past it to find the
     * real owner, so every consumer of either the clone or the original shares one
     * gradient list and no explicit merge is needed here.
     */
    @Override
    public List<SDVariable> doDiff(List<SDVariable> f1) {
        return Collections.singletonList(f1.get(0));
    }
}
