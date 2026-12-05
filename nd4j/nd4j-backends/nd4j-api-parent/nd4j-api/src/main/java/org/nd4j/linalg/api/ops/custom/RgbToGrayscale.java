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
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;

import java.util.Collections;
import java.util.List;
import org.nd4j.linalg.api.ops.DynamicCustomOp;

@NoArgsConstructor
public class RgbToGrayscale extends DynamicCustomOp {

    public RgbToGrayscale(INDArray image) {
        addInputArgument(image);
    }

    public RgbToGrayscale(SameDiff sameDiff, SDVariable image) {
        super(sameDiff, new SDVariable[]{image});
    }

    @Override
    public List<SDVariable> doDiff(List<SDVariable> gradients) {
        if (!arg().dataType().isFPType()) return Collections.singletonList(sameDiff.zerosLike(arg()));
        int axis = numIArguments() > 0 ? getIArgument(0).intValue() : -1;
        SDVariable eps = gradients.get(0);
        return Collections.singletonList(sameDiff.concat(axis, eps.mul(0.2989f), eps.mul(0.5870f), eps.mul(0.1140f)));
    }

    @Override
    public List<DataType> calculateOutputDataTypes(List<DataType> types) {
        return Collections.singletonList(types.get(0));
    }

    @Override
    public String opName() {
        return "rgb_to_grs";
    }

}
