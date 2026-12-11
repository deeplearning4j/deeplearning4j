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

import lombok.Getter;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.common.base.Preconditions;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.api.ops.ValueInputDataTypes;
import org.nd4j.linalg.api.ops.impl.layers.recurrent.config.LSTMConfiguration;
import org.nd4j.linalg.api.ops.impl.layers.recurrent.weights.LSTMWeights;
import org.tensorflow.framework.AttrValue;
import org.tensorflow.framework.GraphDef;
import org.tensorflow.framework.NodeDef;

import java.util.Arrays;
import java.util.Collections;
import java.util.List;
import java.util.Map;

public class LSTMBlockCell extends DynamicCustomOp {

    private LSTMConfiguration configuration;

    @Getter
    private LSTMWeights weights;

    public LSTMBlockCell() {
    }

    public LSTMBlockCell(SameDiff sameDiff, SDVariable x, SDVariable cLast, SDVariable yLast, LSTMWeights weights, LSTMConfiguration configuration) {
        super(null, sameDiff, weights.argsWithInputs(x, cLast, yLast));
        this.configuration = configuration;
        this.weights = weights;
        addIArgument(configuration.iArgs(false));
        addTArgument(configuration.tArgs());
    }

    public LSTMBlockCell(INDArray x, INDArray cLast, INDArray yLast, LSTMWeights lstmWeights, LSTMConfiguration lstmConfiguration) {
        super(null, null, lstmWeights.argsWithInputs(x, cLast, yLast));
        this.configuration = lstmConfiguration;
        this.weights = lstmWeights;
        addIArgument(configuration.iArgs(false));
        addTArgument(configuration.tArgs());
    }


    @Override
    public List<DataType> calculateOutputDataTypes(List<DataType> inputDataTypes) {
        Preconditions.checkState(inputDataTypes != null && inputDataTypes.size() == 8, "Expected exactly 8 inputs to LSTMBlockCell, got %s", inputDataTypes);
        //7 outputs of one type: the join of the floating types of x, the two states, the weights and the biases.
        //Native converts each of the eight inputs to it
        DataType dt = ValueInputDataTypes.joinOfFloating(inputDataTypes);
        return Arrays.asList(dt, dt, dt, dt, dt, dt, dt);
    }

    @Override
    public void configureFromArguments() {
        super.configureFromArguments();
        if (configuration == null && (!iArguments.isEmpty() || !tArguments.isEmpty())) {
            boolean peepHole = !iArguments.isEmpty() && iArguments.get(0) != 0;
            double forgetBias = !tArguments.isEmpty() ? tArguments.get(0) : 0.0;
            double clippingCellValue = tArguments.size() > 1 ? tArguments.get(1) : 0.0;
            this.configuration = LSTMConfiguration.builder()
                    .peepHole(peepHole)
                    .forgetBias(forgetBias)
                    .clippingCellValue(clippingCellValue)
                    .build();
        }
    }

    @Override
    public List<SDVariable> doDiff(List<SDVariable> grads) {
        if (configuration == null) {
            configureFromArguments();
        }
        SDVariable x = arg(0);
        SDVariable cLast = arg(1);
        SDVariable yLast = arg(2);
        SDVariable W = arg(3);
        SDVariable Wci = arg(4);
        SDVariable Wcf = arg(5);
        SDVariable Wco = arg(6);
        SDVariable b = arg(7);
        boolean peephole = configuration.isPeepHole();
        double forgetBias = configuration.getForgetBias();
        double clippingCellValue = configuration.getClippingCellValue();

        RecurrentCellMath.LstmBlockForward fwd = RecurrentCellMath.lstmBlockForward(sameDiff, x, cLast, yLast,
                W, Wci, Wcf, Wco, b, peephole, forgetBias, clippingCellValue);
        RecurrentCellMath.LstmBlockBackward bw = RecurrentCellMath.lstmBlockBackward(sameDiff, x, cLast, yLast,
                W, Wci, Wcf, Wco, fwd, peephole, clippingCellValue,
                grads.get(0), grads.get(1), grads.get(2), grads.get(3), grads.get(4), grads.get(5), grads.get(6));

        SDVariable dWci = bw.dWci != null ? bw.dWci : sameDiff.zerosLike(Wci);
        SDVariable dWcf = bw.dWcf != null ? bw.dWcf : sameDiff.zerosLike(Wcf);
        SDVariable dWco = bw.dWco != null ? bw.dWco : sameDiff.zerosLike(Wco);
        return Arrays.asList(bw.dX, bw.dCLast, bw.dYLast, bw.dW, dWci, dWcf, dWco, bw.dB);
    }

    @Override
    public void initFromTensorFlow(NodeDef nodeDef, SameDiff initWith, Map<String, AttrValue> attributesForNode, GraphDef graph) {
        configuration = LSTMConfiguration.builder()
                .forgetBias(attributesForNode.get("forget_bias").getF())
                .clippingCellValue(attributesForNode.get("cell_clip").getF())
                .peepHole(attributesForNode.get("use_peephole").getB())
                .build();
        addIArgument(configuration.iArgs(false));
        addTArgument(configuration.tArgs());
    }

    @Override
    public String opName() {
        return "lstmBlockCell";
    }

    @Override
    public Map<String, Object> propertiesForFunction() {
        if(configuration != null)
            return configuration.toProperties(false);
        return Collections.emptyMap();
    }

    @Override
    public String tensorflowName() {
        return "LSTMBlockCell";
    }

}
