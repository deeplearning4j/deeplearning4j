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
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.common.base.Preconditions;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;

import java.util.Collections;
import java.util.List;

@NoArgsConstructor
public class RgbToYuv extends DynamicCustomOp {
    public RgbToYuv(INDArray input) {
        addInputArgument(input);
    }

    public RgbToYuv(SameDiff sameDiff, SDVariable input) {
        super(sameDiff, new SDVariable[]{input});
    }

    @Override
    public String opName() {
        return "rgb_to_yuv";
    }

    @Override
    public List<SDVariable> doDiff(List<SDVariable> gradients) {
        int axis = numIArguments() > 0 ? getIArgument(0).intValue() : -1;
        return Collections.singletonList(ColorGradientSupport.linearTranspose(sameDiff, gradients.get(0), axis,
                new double[][]{{0.299, -0.14714119, 0.61497538}, {0.587, -0.2888691, -0.51496512},
                        {0.114, 0.43601035, -0.10001026}}));
    }

    @Override
    public List<DataType> calculateOutputDataTypes(List<DataType> inputDataTypes){
        int n = args().length;
        Preconditions.checkState(inputDataTypes != null && inputDataTypes.size() == n, "Expected %s input data types for %s, got %s", n, getClass(), inputDataTypes);
        return Collections.singletonList(inputDataTypes.get(0));
    }
}
