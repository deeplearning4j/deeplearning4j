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

import java.util.Arrays;
import java.util.List;
import java.util.Map;
import lombok.Getter;
import onnx.Onnx;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.common.base.Preconditions;
import org.nd4j.imports.NoOpNameFoundException;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.api.ops.ValueInputDataTypes;
import org.nd4j.linalg.api.ops.impl.layers.recurrent.weights.SRUWeights;
import org.tensorflow.framework.AttrValue;
import org.tensorflow.framework.GraphDef;
import org.tensorflow.framework.NodeDef;

public class SRUCell extends DynamicCustomOp {

    @Getter
    private SRUWeights weights;

    public SRUCell() {
    }

    public SRUCell(SameDiff sameDiff, SDVariable x, SDVariable cLast, SRUWeights weights) {
        super(null, sameDiff, weights.argsWithInputs(x, cLast));
        this.weights = weights;
    }



    public SRUCell(INDArray x, INDArray cLast, SRUWeights sruWeights) {
        super(null, null, sruWeights.argsWithInputs(x, cLast));
        this.weights = sruWeights;
    }


    @Override
    public String opName() {
        return "sruCell";
    }

    /**
     * Native {@code sruCell} (libnd4j ops/declarable/generic/nn/recurrent/sruCell.cpp) takes four value inputs
     * (x, cLast, w, b) that each admit any type, and returns two floating outputs, the cell output {@code h} and the
     * cell state {@code c}, of one type: the join of the floating types among the four inputs, the default floating
     * type when none is floating. Native converts each input to it and never narrows a floating one.
     */
    @Override
    public List<DataType> calculateOutputDataTypes(List<DataType> inputDataTypes) {
        Preconditions.checkState(inputDataTypes != null && inputDataTypes.size() == 4,
                "Expected exactly 4 inputs to SRUCell, got %s", inputDataTypes);
        DataType dt = ValueInputDataTypes.joinOfFloating(inputDataTypes);
        return Arrays.asList(dt, dt);
    }

    /**
     * Native {@code sruCell} (libnd4j/include/ops/declarable/helpers/cpu/sru.cpp's sruCell body) takes a
     * single combined weight {@code w=[inSize,3*inSize]} - columns {@code [0,inSize)} for the
     * candidate, {@code [inSize,2*inSize)} for the forget gate, {@code [2*inSize,3*inSize)} for the
     * reset gate - used directly as {@code x@w} (no transpose), unlike {@link RecurrentCellMath#sruForward}'s
     * {@code Wz}/{@code Wf}/{@code Wr} params, built for the full-sequence {@code sru} op's
     * transposed {@code [3*inSize,inSize]} convention (same file, {@code sruTimeLoop}'s doc
     * comment) and consumed through {@code mmulNT}/{@code mmulTN}. Transposing each column slice
     * before the call (and transposing the three weight-gradient slices back before reassembling
     * {@code dW}) reconciles the two conventions exactly, since {@code mmulNT(x, W^T) = x@W}
     * algebraically - the gate math itself ({@code candidate/forget/reset -> c -> h}) is otherwise
     * identical between {@code sruCell} and a single step of {@code sru}.
     */
    @Override
    public List<SDVariable> doDiff(List<SDVariable> grads) {
        SDVariable x = arg(0);
        SDVariable c0 = arg(1);
        SDVariable w = arg(2);
        SDVariable b = arg(3);
        // Three/two equal splits along a constant axis need no size value at all - sd.split's
        // num_split is a compile-time constant, so this works even when w/b are themselves
        // ARRAY-typed (the output of a cast, concat, or PEFT/optimizer weight merge), not just a
        // statically-shaped leaf.
        SDVariable[] wSplit = sameDiff.split(w, 3, 1);
        SDVariable WzT = sameDiff.transpose(wSplit[0]);
        SDVariable WfT = sameDiff.transpose(wSplit[1]);
        SDVariable WrT = sameDiff.transpose(wSplit[2]);
        SDVariable[] bSplit = sameDiff.split(b, 2, 0);
        SDVariable bf = bSplit[0];
        SDVariable br = bSplit[1];

        RecurrentCellMath.SruForward fwd = RecurrentCellMath.sruForward(sameDiff, x, c0, WzT, WfT, WrT, bf, br);
        RecurrentCellMath.SruBackward bw = RecurrentCellMath.sruBackward(sameDiff, fwd, grads.get(0), grads.get(1));

        SDVariable dW = sameDiff.concat(1, sameDiff.transpose(bw.dWz), sameDiff.transpose(bw.dWf),
                sameDiff.transpose(bw.dWr));
        SDVariable dB = sameDiff.concat(0, bw.dBf, bw.dBr);
        return Arrays.asList(bw.dX, bw.dC0, dW, dB);
    }


    @Override
    public String onnxName() {
        throw new NoOpNameFoundException("No onnx name found for " + opName());
    }

    @Override
    public String tensorflowName() {
        throw new NoOpNameFoundException("No tensorflow name found for " + opName());
    }

    @Override
    public void initFromTensorFlow(NodeDef nodeDef, SameDiff initWith, Map<String, AttrValue> attributesForNode, GraphDef graph) {
        super.initFromTensorFlow(nodeDef, initWith, attributesForNode, graph);
    }

    @Override
    public void initFromOnnx(Onnx.NodeProto node, SameDiff initWith, Map<String, Onnx.AttributeProto> attributesForNode, Onnx.GraphProto graph) {
        super.initFromOnnx(node, initWith, attributesForNode, graph);
    }

}
