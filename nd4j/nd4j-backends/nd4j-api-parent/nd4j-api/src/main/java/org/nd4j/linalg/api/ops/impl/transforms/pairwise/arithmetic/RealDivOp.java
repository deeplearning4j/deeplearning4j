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

package org.nd4j.linalg.api.ops.impl.transforms.pairwise.arithmetic;

import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.common.base.Preconditions;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.impl.transforms.BaseDynamicTransformOp;
import org.nd4j.linalg.api.ops.impl.transforms.pairwise.arithmetic.bp.DivBpOp;
import org.nd4j.linalg.api.shape.Shape;
import org.nd4j.linalg.factory.Nd4j;

import java.util.Collections;
import java.util.List;

/**
 * RealDivision operation
 *
 * @author Adam Gibson
 */
public class RealDivOp extends BaseDynamicTransformOp {

    public RealDivOp() {}

    public RealDivOp(SameDiff sameDiff, SDVariable[] args, boolean inPlace) {
        super(sameDiff, args, inPlace);
    }

    public RealDivOp(INDArray[] inputs, INDArray[] outputs) {
        super(inputs, outputs);
    }


    @Override
    public String opName() {
        return "realdiv";
    }

    @Override
    public String onnxName() {
        return "RealDiv";
    }

    @Override
    public String tensorflowName() {
        return "RealDiv";
    }



    @Override
    public List<DataType> calculateOutputDataTypes(List<DataType> dataTypes) {
        Preconditions.checkState(dataTypes != null && dataTypes.size() == 2, "Expected exactly 2 input datatypes for %s, got input %s", getClass(), dataTypes);
        // Native's output is floating (realdiv.cpp): the operands' pairwise type when that is floating,
        // else both operands are converted to the default floating point type.
        DataType pairwise = Shape.pickPairwiseDataType(dataTypes.get(0), dataTypes.get(1));
        // FP8 is a storage type no floating-only output mask names (native ALL_FLOATS is HALF, FLOAT, DOUBLE and
        // BFLOAT16): native's output rule then takes the mask's first concrete type, HALF, which holds every FLOAT8
        // and FLOAT8_E5M2 value exactly (DataTypeAdmission.h pickOutputDataType).
        if (pairwise == DataType.FLOAT8 || pairwise == DataType.FLOAT8_E5M2)
            return Collections.singletonList(DataType.HALF);
        return Collections.singletonList(pairwise.isFPType() ? pairwise : Nd4j.defaultFloatingPointType());
    }

    @Override
    public List<SDVariable> doDiff(List<SDVariable> i_v) {
        return new DivBpOp(sameDiff, larg(), rarg(), i_v.get(0)).outputs();
    }


}
