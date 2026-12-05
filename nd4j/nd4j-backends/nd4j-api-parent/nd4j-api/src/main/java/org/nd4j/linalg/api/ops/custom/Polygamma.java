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
package org.nd4j.linalg.api.ops.custom;

import lombok.NonNull;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.common.base.Preconditions;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;

import java.util.Arrays;
import java.util.Collections;
import java.util.List;

public class Polygamma extends DynamicCustomOp {

    public Polygamma() {}

    public Polygamma(@NonNull INDArray n, @NonNull INDArray x) {
        Preconditions.checkArgument(Arrays.equals(n.shape(), x.shape()),
                "Polygamma: n and x must have the same shapes, got %s and %s", Arrays.toString(n.shape()),
                Arrays.toString(x.shape()));
        addInputArgument(n,x);
    }

    public Polygamma(@NonNull INDArray n, @NonNull INDArray x, INDArray output) {
        this(n,x);
        if (output != null) {
            addOutputArgument(output);
        }
    }

    public Polygamma(@NonNull SameDiff sameDiff, @NonNull SDVariable n, @NonNull SDVariable x) {
        super("", sameDiff, new SDVariable[]{n ,x});
    }

    @Override
    public String opName() {
        return "polygamma";
    }

    @Override
    public List<SDVariable> doDiff(List<SDVariable> gradients) {
        // The order is a discrete parameter; the continuous argument raises the order by one.
        return Arrays.asList(sameDiff.zerosLike(arg(0)),
                gradients.get(0).mul(sameDiff.math().polygamma(arg(0).add(1), arg(1))));
    }

    @Override
    public String tensorflowName() {
        return "Polygamma";
    }

    @Override
    public List<DataType> calculateOutputDataTypes(List<DataType> inputDataTypes){
        int n = args().length;
        Preconditions.checkState(inputDataTypes != null && inputDataTypes.size() == n, "Expected %s input data types for %s, got %s", n, getClass(), inputDataTypes);
        return Collections.singletonList(inputDataTypes.get(0));
    }
}
