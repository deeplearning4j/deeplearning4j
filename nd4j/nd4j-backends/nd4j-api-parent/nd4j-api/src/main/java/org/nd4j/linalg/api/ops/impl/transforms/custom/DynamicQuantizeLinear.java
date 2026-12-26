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

import java.util.Arrays;
import java.util.Collections;
import java.util.List;
import java.util.Map;

/**
 * Native ONNX DynamicQuantizeLinear op: computes dynamic per-tensor UINT8 quantization
 * (y [UINT8], y_scale [scalar FP], y_zero_point [scalar UINT8]) in a single fused kernel.
 */
@NoArgsConstructor
public class DynamicQuantizeLinear extends DynamicCustomOp {

    public DynamicQuantizeLinear(INDArray input) {
        super(new INDArray[]{input}, null);
    }

    public DynamicQuantizeLinear(SameDiff sameDiff, SDVariable input) {
        super(null, sameDiff, new SDVariable[]{input}, false);
    }

    @Override
    public String opName() {
        return "dynamic_quantize_linear";
    }

    @Override
    public List<DataType> calculateOutputDataTypes(List<DataType> inputDataTypes) {
        DataType scaleType = (inputDataTypes != null && !inputDataTypes.isEmpty() && inputDataTypes.get(0).isFPType())
                ? inputDataTypes.get(0)
                : DataType.FLOAT;
        return Arrays.asList(DataType.UINT8, scaleType, DataType.UINT8);
    }

    @Override
    public int getNumOutputs() {
        return 3;
    }

    @Override
    public Map<String, Object> propertiesForFunction() {
        return Collections.emptyMap();
    }
}
