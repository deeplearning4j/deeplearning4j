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

import lombok.NoArgsConstructor;
import lombok.NonNull;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.common.base.Preconditions;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;

import java.util.Collections;
import java.util.List;

/**
 * Elementwise base-10 logarithm: out = log10(x), libnd4j's Log10 op. Each element is evaluated in double and
 * narrowed once to x's floating point type; log10(0) is -infinity and a negative element is NaN.
 */
@NoArgsConstructor
public class Log10 extends DynamicCustomOp {

    public Log10(@NonNull INDArray x) {
        addInputArgument(x);
    }

    public Log10(@NonNull INDArray x, INDArray output) {
        this(x);
        if (output != null) {
            addOutputArgument(output);
        }
    }

    public Log10(@NonNull SameDiff sameDiff, @NonNull SDVariable x) {
        super("", sameDiff, new SDVariable[]{x});
    }

    @Override
    public String opName() {
        return "log10";
    }

    @Override
    public List<SDVariable> doDiff(List<SDVariable> gradients) {
        // d/dx log10(x) = 1 / (x * ln(10))
        return Collections.singletonList(gradients.get(0).div(arg().mul(Math.log(10.0))));
    }

    @Override
    public List<DataType> calculateOutputDataTypes(List<DataType> inputDataTypes) {
        int n = args().length;
        Preconditions.checkState(inputDataTypes != null && inputDataTypes.size() == n,
                "Expected %s input data types for %s, got %s", n, getClass(), inputDataTypes);
        return Collections.singletonList(inputDataTypes.get(0));
    }
}
