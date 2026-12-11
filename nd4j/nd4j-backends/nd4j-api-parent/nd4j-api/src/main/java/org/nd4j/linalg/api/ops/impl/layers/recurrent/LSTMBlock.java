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
import lombok.NonNull;
import org.nd4j.autodiff.samediff.SDIndex;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.common.base.Preconditions;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.api.ops.ValueInputDataTypes;
import org.nd4j.linalg.api.ops.impl.layers.recurrent.config.LSTMConfiguration;
import org.nd4j.linalg.api.ops.impl.layers.recurrent.config.RnnDataFormat;
import org.nd4j.linalg.api.ops.impl.layers.recurrent.weights.LSTMWeights;
import org.tensorflow.framework.AttrValue;
import org.tensorflow.framework.GraphDef;
import org.tensorflow.framework.NodeDef;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.List;
import java.util.Map;

public class LSTMBlock extends DynamicCustomOp {

    private LSTMConfiguration configuration;

    @Getter
    private LSTMWeights weights;

    public LSTMBlock() {
    }

    public LSTMBlock(@NonNull SameDiff sameDiff, SDVariable maxTSLength, SDVariable x, SDVariable cLast, SDVariable yLast, LSTMWeights weights, LSTMConfiguration configuration) {
        super(null, sameDiff, weights.argsWithInputs(maxTSLength, x, cLast, yLast));
        this.configuration = configuration;
        this.weights = weights;
        addIArgument(configuration.iArgs(true));
        addTArgument(configuration.tArgs());
    }

    public LSTMBlock(INDArray x, INDArray cLast, INDArray yLast, INDArray maxTSLength, LSTMWeights lstmWeights, LSTMConfiguration lstmConfiguration) {
        super(null, null, lstmWeights.argsWithInputs(maxTSLength, x, cLast, yLast));
        this.configuration = lstmConfiguration;
        this.weights = lstmWeights;
        addIArgument(configuration.iArgs(true));
        addTArgument(configuration.tArgs());
    }

    @Override
    public List<DataType> calculateOutputDataTypes(List<DataType> inputDataTypes) {
        Preconditions.checkState(inputDataTypes != null && inputDataTypes.size() == 9, "Expected exactly 9 inputs to LSTMBlock, got %s", inputDataTypes);
        //7 outputs of one type: the join of the floating types of x, the two states, the weights and the biases
        //(inputs 1 to 8). Native converts each of them to it. Input 0 is the max sequence length: it is never
        //converted and takes no part in the type
        DataType dt = ValueInputDataTypes.joinOfFloating(inputDataTypes.subList(1, inputDataTypes.size()));
        return Arrays.asList(dt, dt, dt, dt, dt, dt, dt);
    }

    @Override
    public void configureFromArguments() {
        super.configureFromArguments();
        if (configuration == null && (!iArguments.isEmpty() || !tArguments.isEmpty())) {
            boolean peepHole = !iArguments.isEmpty() && iArguments.get(0) != 0;
            RnnDataFormat dataFormat = iArguments.size() > 1
                    ? RnnDataFormat.values()[iArguments.get(1).intValue()]
                    : RnnDataFormat.TNS;
            double forgetBias = !tArguments.isEmpty() ? tArguments.get(0) : 0.0;
            double clippingCellValue = tArguments.size() > 1 ? tArguments.get(1) : 0.0;
            this.configuration = LSTMConfiguration.builder()
                    .peepHole(peepHole)
                    .dataFormat(dataFormat)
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
        SDVariable maxTSLength = arg(0);
        SDVariable x = arg(1);
        SDVariable cLast = arg(2);
        SDVariable yLast = arg(3);
        SDVariable W = arg(4);
        SDVariable Wci = arg(5);
        SDVariable Wcf = arg(6);
        SDVariable Wco = arg(7);
        SDVariable b = arg(8);
        boolean peephole = configuration.isPeepHole();
        double forgetBias = configuration.getForgetBias();
        double clippingCellValue = configuration.getClippingCellValue();
        int dataFormatOrdinal = configuration.getDataFormat().ordinal();

        long[] toTns = dataFormatOrdinal == 0 ? null : (dataFormatOrdinal == 1 ? new long[]{2, 0, 1} : new long[]{1, 0, 2});

        SDVariable xTns = toTns == null ? x : x.permute(toTns);
        List<SDVariable> gTns = new ArrayList<>();
        for (SDVariable g : grads) {
            gTns.add(toTns == null ? g : g.permute(toTns));
        }
        SDVariable dISeq = gTns.get(0), dCSeq = gTns.get(1), dFSeq = gTns.get(2), dOSeq = gTns.get(3),
                dZSeq = gTns.get(4), dHSeq = gTns.get(5), dYSeq = gTns.get(6);
        // maxTSLength (native lstmBlockTimeLoop, libnd4j/include/ops/declarable/helpers/impl/lstm.cpp)
        // is a single scalar shared across the whole batch - not a per-row vector like GRU/
        // LSTMLayerBp's seqLen - bounding how many leading timesteps native actually computes;
        // every output at t >= maxTSLength is zero-filled there, independent of x/W/etc, so its
        // gradient contribution must be zero too. Backprop's per-step formula is linear/homogeneous
        // in its seven incoming gradients (every term either scales or sums one of them), so
        // zeroing dISeq/dCSeq/dFSeq/dOSeq/dZSeq/dHSeq/dYSeq at t>=maxTSLength is sufficient on its
        // own: by induction backward from T-1, the dCLast/dYLast carry entering the last active
        // step (t=maxTSLength-1) comes out exactly zero, so that step's own external gradient is
        // unaffected - exactly as if the sequence had simply ended at maxTSLength-1.
        SDVariable maxTSLengthFloat = maxTSLength.castTo(dCSeq.dataType());

        // xTns is permuted (an ARRAY) even when toTns==null (x itself can already be an ARRAY in
        // any real backprop graph), so getShape() cannot drive a Java for-loop over T here either;
        // delegate to the whileLoop/TensorArray reconstruction (RecurrentCellMath#lstmBlockDynamicBackward)
        // whenever it is unreadable or unknown.
        long[] xTnsShape = xTns.getShape();
        if (xTnsShape == null || xTnsShape[0] < 0) {
            RecurrentCellMath.LstmBlockDynamicResult dyn = RecurrentCellMath.lstmBlockDynamicBackward(sameDiff,
                    xTns, cLast, yLast, W, Wci, Wcf, Wco, b, peephole, forgetBias, clippingCellValue,
                    maxTSLengthFloat, dISeq, dCSeq, dFSeq, dOSeq, dZSeq, dHSeq, dYSeq, dCSeq.dataType());
            SDVariable dXDynTns = dyn.dX;
            SDVariable dXDyn = toTns == null ? dXDynTns : dXDynTns.permute(RecurrentCellMath.inversePermute(toTns));
            List<SDVariable> dynResult = new ArrayList<>();
            dynResult.add(sameDiff.zerosLike(maxTSLength));
            dynResult.add(dXDyn);
            dynResult.add(dyn.dCLast);
            dynResult.add(dyn.dYLast);
            dynResult.add(dyn.dW);
            dynResult.add(dyn.dWci);
            dynResult.add(dyn.dWcf);
            dynResult.add(dyn.dWco);
            dynResult.add(dyn.dB);
            return dynResult;
        }
        long T = xTnsShape[0];

        List<SDVariable> xSteps = new ArrayList<>();
        List<SDVariable> cLastSteps = new ArrayList<>();
        List<SDVariable> yLastSteps = new ArrayList<>();
        List<RecurrentCellMath.LstmBlockForward> fwdSteps = new ArrayList<>();
        SDVariable cPrev = cLast, yPrev = yLast;
        for (int t = 0; t < T; t++) {
            SDVariable xt = xTns.get(SDIndex.point(t), SDIndex.all(), SDIndex.all());
            RecurrentCellMath.LstmBlockForward fwd = RecurrentCellMath.lstmBlockForward(sameDiff, xt, cPrev, yPrev,
                    W, Wci, Wcf, Wco, b, peephole, forgetBias, clippingCellValue);
            xSteps.add(xt);
            cLastSteps.add(cPrev);
            yLastSteps.add(yPrev);
            fwdSteps.add(fwd);
            cPrev = fwd.c;
            yPrev = fwd.y;
        }

        SDVariable[] dXSteps = new SDVariable[(int) T];
        SDVariable carriedDCLast = null, carriedDYLast = null;
        SDVariable dW = null, dWci = null, dWcf = null, dWco = null, dB = null;
        for (int t = (int) T - 1; t >= 0; t--) {
            SDVariable dIT = dISeq.get(SDIndex.point(t), SDIndex.all(), SDIndex.all());
            SDVariable dCT = dCSeq.get(SDIndex.point(t), SDIndex.all(), SDIndex.all());
            SDVariable dFT = dFSeq.get(SDIndex.point(t), SDIndex.all(), SDIndex.all());
            SDVariable dOT = dOSeq.get(SDIndex.point(t), SDIndex.all(), SDIndex.all());
            SDVariable dZT = dZSeq.get(SDIndex.point(t), SDIndex.all(), SDIndex.all());
            SDVariable dHT = dHSeq.get(SDIndex.point(t), SDIndex.all(), SDIndex.all());
            SDVariable dYT = dYSeq.get(SDIndex.point(t), SDIndex.all(), SDIndex.all());
            SDVariable stepMask = sameDiff.gt(maxTSLengthFloat, (double) t).castTo(dCSeq.dataType());
            dIT = dIT.mul(stepMask);
            dCT = dCT.mul(stepMask);
            dFT = dFT.mul(stepMask);
            dOT = dOT.mul(stepMask);
            dZT = dZT.mul(stepMask);
            dHT = dHT.mul(stepMask);
            dYT = dYT.mul(stepMask);
            if (carriedDCLast != null) dCT = dCT.add(carriedDCLast);
            if (carriedDYLast != null) dYT = dYT.add(carriedDYLast);

            RecurrentCellMath.LstmBlockBackward bw = RecurrentCellMath.lstmBlockBackward(sameDiff, xSteps.get(t),
                    cLastSteps.get(t), yLastSteps.get(t), W, Wci, Wcf, Wco, fwdSteps.get(t), peephole,
                    clippingCellValue, dIT, dCT, dFT, dOT, dZT, dHT, dYT);

            dXSteps[t] = bw.dX;
            carriedDCLast = bw.dCLast;
            carriedDYLast = bw.dYLast;
            dW = dW == null ? bw.dW : dW.add(bw.dW);
            dWci = dWci == null ? bw.dWci : dWci.add(bw.dWci);
            dWcf = dWcf == null ? bw.dWcf : dWcf.add(bw.dWcf);
            dWco = dWco == null ? bw.dWco : dWco.add(bw.dWco);
            dB = dB == null ? bw.dB : dB.add(bw.dB);
        }
        if (dWci == null) dWci = sameDiff.zerosLike(Wci);
        if (dWcf == null) dWcf = sameDiff.zerosLike(Wcf);
        if (dWco == null) dWco = sameDiff.zerosLike(Wco);

        SDVariable dXTns = sameDiff.stack(0, dXSteps);
        SDVariable dX = toTns == null ? dXTns : dXTns.permute(RecurrentCellMath.inversePermute(toTns));

        List<SDVariable> result = new ArrayList<>();
        result.add(sameDiff.zerosLike(maxTSLength));
        result.add(dX);
        result.add(carriedDCLast);
        result.add(carriedDYLast);
        result.add(dW);
        result.add(dWci);
        result.add(dWcf);
        result.add(dWco);
        result.add(dB);
        return result;
    }

    @Override
    public void initFromTensorFlow(NodeDef nodeDef, SameDiff initWith, Map<String, AttrValue> attributesForNode, GraphDef graph) {
        configuration = LSTMConfiguration.builder()
                .forgetBias(attributesForNode.get("forget_bias").getF())
                .clippingCellValue(attributesForNode.get("cell_clip").getF())
                .peepHole(attributesForNode.get("use_peephole").getB())
                .dataFormat(RnnDataFormat.TNS)  //Always time major for TF BlockLSTM
                .build();
        addIArgument(configuration.iArgs(true));
        addTArgument(configuration.tArgs());
    }

    @Override
    public String opName() {
        return "lstmBlock";
    }

    @Override
    public Map<String, Object> propertiesForFunction() {
        if(configuration != null)
            return configuration.toProperties(true);
        else
            return Collections.emptyMap();
    }

    @Override
    public String tensorflowName() {
        return "BlockLSTM";
    }

}
