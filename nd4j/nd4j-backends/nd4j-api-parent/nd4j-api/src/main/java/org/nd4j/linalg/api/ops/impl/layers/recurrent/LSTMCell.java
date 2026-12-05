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

package org.nd4j.linalg.api.ops.impl.layers.recurrent;

import lombok.NoArgsConstructor;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.common.base.Preconditions;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.api.ops.ValueInputDataTypes;
import org.nd4j.linalg.api.ops.impl.layers.recurrent.config.LSTMCellConfiguration;

import java.util.Arrays;
import java.util.List;
import java.util.Map;

@NoArgsConstructor
public class LSTMCell extends DynamicCustomOp {

    private LSTMCellConfiguration configuration;

    public LSTMCell(SameDiff sameDiff, LSTMCellConfiguration configuration) {
        super(null, sameDiff, configuration.args());
        this.configuration = configuration;
        addIArgument(configuration.iArgs());
        addTArgument(configuration.tArgs());

    }

    @Override
    public Map<String, Object> propertiesForFunction() {
        return configuration.toProperties();
    }

    @Override
    public String opName() {
        return "lstmCell";
    }

    /**
     * Native {@code lstmCell} (libnd4j ops/declarable/generic/nn/recurrent/lstmCell.cpp) takes eight value inputs
     * (x, hLast, cLast, Wx, Wh, Wc, Wp, b) that each admit any type, and returns two floating outputs, the cell output
     * {@code h} and the cell state {@code c}, of one type: the join of the floating types among the eight inputs, the
     * default floating type when none is floating. Native converts each input to it and never narrows a floating one.
     */
    @Override
    public List<DataType> calculateOutputDataTypes(List<DataType> inputDataTypes) {
        Preconditions.checkState(inputDataTypes != null && inputDataTypes.size() == 8,
                "Expected exactly 8 inputs to LSTMCell, got %s", inputDataTypes);
        DataType dt = ValueInputDataTypes.joinOfFloating(inputDataTypes);
        return Arrays.asList(dt, dt);
    }


    @Override
    public String onnxName() {
        return  "LSTM";
    }

    @Override
    public String tensorflowName() {
        return super.tensorflowName();
    }
}
