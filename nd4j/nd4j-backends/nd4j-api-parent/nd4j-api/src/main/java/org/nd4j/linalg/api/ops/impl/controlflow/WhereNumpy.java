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

package org.nd4j.linalg.api.ops.impl.controlflow;

import lombok.NoArgsConstructor;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.common.base.Preconditions;
import org.nd4j.linalg.api.buffer.DataBuffer;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.api.ops.OpContext;
import org.nd4j.linalg.factory.Nd4j;

import java.util.Collections;
import java.util.List;

/**
 *
 */
@NoArgsConstructor
public class WhereNumpy extends DynamicCustomOp {
    public WhereNumpy(SameDiff sameDiff, SDVariable[] args) {
        super(null, sameDiff, args);
    }

    public WhereNumpy(String opName, INDArray[] inputs, INDArray[] outputs, List<Double> tArguments, List<Long> iArguments) {
        super(opName, inputs, outputs, tArguments, iArguments);
    }

    public WhereNumpy(INDArray[] inputs, INDArray[] outputs) {
        super(null, inputs, outputs);
    }

    public WhereNumpy(SameDiff sameDiff, SDVariable[] args, boolean inPlace) {
        super(null, sameDiff, args, inPlace);
    }

    // where_np.cpp reads the BOOL condition as input 0 and x/y as inputs 1/2; these
    // convenience signatures keep their (x, y, condition) parameter order but wire native order.
    public WhereNumpy(SameDiff sd, SDVariable x, SDVariable y, SDVariable condition) {
        this(sd,new SDVariable[]{condition,x,y});
    }

    public WhereNumpy(INDArray x, INDArray y, INDArray condition) {
        this(new INDArray[]{condition,x,y},null);
    }

    // Single-input coordinate form: one INT64 vector per condition axis.
    public WhereNumpy(SameDiff sd, SDVariable condition) {
        this(sd,new SDVariable[]{condition});
    }

    public WhereNumpy(INDArray condition) {
        this(new INDArray[]{condition},null);
    }

    /**
     * where_np.cpp: the single-input coordinate form returns one vector per condition axis, each
     * in the requested D_ARG(0) type (INT64 when none is requested; a string type is refused, as
     * native's shape function refuses it); the three-input form returns one output.
     */
    @Override
    public int getNumOutputs() {
        if (sameDiff != null && args().length == 1) {
            long[] conditionShape = arg(0).getShape();
            if (conditionShape != null && conditionShape.length > 0) return conditionShape.length;
        }
        return -1;
    }

    @Override
    public List<DataType> calculateOutputDataTypes(List<DataType> dataTypes) {
        Preconditions.checkState(dataTypes != null && (dataTypes.size() == 1 || dataTypes.size() == 3),
                "where_np expects 1 or 3 inputs, got %s", dataTypes);
        Preconditions.checkState(dataTypes.get(0) == DataType.BOOL,
                "where_np condition (input 0) must be BOOL, got %s", dataTypes.get(0));
        if (dataTypes.size() == 3) return Collections.singletonList(dataTypes.get(1));
        DataType coordinateType = DataType.INT64;
        if (dArguments != null && !dArguments.isEmpty()) {
            coordinateType = dArguments.get(0);
            Preconditions.checkState(coordinateType != DataType.UTF8 && coordinateType != DataType.UTF16
                            && coordinateType != DataType.UTF32,
                    "where_np: coordinate outputs must be numeric or BOOL, got %s", coordinateType);
        }
        return Collections.nCopies(Math.max(1, getNumOutputs()), coordinateType);
    }


    @Override
    public List<DataBuffer> calculateOutputShape(OpContext oc) {
        // where_np output shape depends on actual condition VALUES (count of true elements).
        // This changes every inference step, so never cache — always recompute from native.
        if (oc == null)
            return Nd4j.getExecutioner().calculateOutputShape(this);
        else
            return Nd4j.getExecutioner().calculateOutputShape(this, oc);
    }

    @Override
    public String opName() {
        return "where_np";
    }
}
