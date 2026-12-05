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
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;

import java.util.ArrayList;
import java.util.List;

/**
 * Whole-array sort, in native key order.
 * <p>
 * Routes through the backend-portable {@code sort} NativeOps free function: host quicksort
 * (CPU {@code SpecialMethods}) or the bitonic/odd-even GPU kernels (CUDA). Admits BOOL plus
 * every numeric type.
 * <p>
 * Input:
 *   0: array to sort
 * <p>
 * Output:
 *   0: sorted array, same shape and dtype as the input
 * <p>
 * Bool args:
 *   0: descending (default: false = ascending)
 *
 * Adam Gibson
 */
@NoArgsConstructor
public class LegacySort extends DynamicCustomOp {

    @Getter private boolean descending = false;

    public LegacySort(INDArray input, boolean descending) {
        super(new INDArray[]{input}, null);
        this.descending = descending;
        addBArgument(descending);
    }

    public LegacySort(SameDiff sameDiff, SDVariable input, boolean descending) {
        super(null, sameDiff, new SDVariable[]{input}, false);
        this.descending = descending;
        addBArgument(descending);
    }

    @Override
    public void configureFromArguments() {
        super.configureFromArguments();
        if (bArguments.size() > 0) this.descending = bArguments.get(0);
    }

    @Override
    public String opName() {
        return "legacy_sort";
    }

    @Override
    public List<DataType> calculateOutputDataTypes(List<DataType> inputDataTypes) {
        return new ArrayList<>(inputDataTypes);
    }

    @Override
    public int getNumOutputs() {
        return 1;
    }
}
