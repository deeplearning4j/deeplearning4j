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
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;

import java.util.Collections;
import java.util.List;
import java.util.Map;

/**
 * Native ONNX ConvInteger op (1D NCW or 2D NCHW, ONNX OIW/OIHW weights)
 * with optional fused FP32 dequantize + bias epilogue.
 * Inputs: 0=X, 1=W, optional 2=x_zero_point, 3=w_zero_point,
 * optional fused epilogue 4=x_scale, 5=w_scale, 6=bias.
 */
@NoArgsConstructor
public class ConvInteger extends DynamicCustomOp {

    public ConvInteger(INDArray[] inputs, long... iArgs) {
        super(inputs, null);
        if (iArgs != null && iArgs.length > 0) {
            addIArgument(iArgs);
        }
    }

    public ConvInteger(SameDiff sameDiff, SDVariable[] inputs, long... iArgs) {
        super(null, sameDiff, inputs, false);
        if (iArgs != null && iArgs.length > 0) {
            addIArgument(iArgs);
        }
    }

    @Override
    public String opName() {
        return "conv_integer";
    }

    @Override
    public List<DataType> calculateOutputDataTypes(List<DataType> inputDataTypes) {
        if (inputDataTypes != null && inputDataTypes.size() >= 6) {
            DataType scaleType = inputDataTypes.get(4);
            return Collections.singletonList(scaleType != null && scaleType.isFPType() ? scaleType : DataType.FLOAT);
        }
        return Collections.singletonList(DataType.INT32);
    }

    @Override
    public int getNumOutputs() {
        return 1;
    }

    @Override
    public Map<String, Object> propertiesForFunction() {
        return Collections.emptyMap();
    }
}
