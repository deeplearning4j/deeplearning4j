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
 * Native ONNX MatMulInteger op with optional fused FP32 dequantize + bias epilogue.
 * Inputs: 0=A, 1=B, optional 2=a_zero_point, 3=b_zero_point,
 * optional fused epilogue 4=a_scale, 5=b_scale, 6=bias.
 */
@NoArgsConstructor
public class MatMulInteger extends DynamicCustomOp {

    public MatMulInteger(INDArray[] inputs) {
        super(inputs, null);
    }

    public MatMulInteger(SameDiff sameDiff, SDVariable[] inputs) {
        super(null, sameDiff, inputs, false);
    }

    @Override
    public String opName() {
        return "matmul_integer";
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
