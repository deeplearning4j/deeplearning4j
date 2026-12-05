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
import lombok.NoArgsConstructor;
import lombok.NonNull;
import onnx.Onnx;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.imports.NoOpNameFoundException;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.api.ops.ValueInputDataTypes;
import org.nd4j.linalg.api.ops.impl.layers.recurrent.weights.SRUWeights;
import org.tensorflow.framework.AttrValue;
import org.tensorflow.framework.GraphDef;
import org.tensorflow.framework.NodeDef;

import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.common.base.Preconditions;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Map;

@NoArgsConstructor
public class SRU extends DynamicCustomOp {

    @Getter
    private SRUWeights weights;

    @Getter
    private SDVariable mask;

    public SRU(@NonNull SameDiff sameDiff, @NonNull SDVariable x, @NonNull SDVariable initialC, SDVariable mask, @NonNull SRUWeights weights) {
        super(null, sameDiff, wrapFilterNull(x, weights.getWeights(), weights.getBias(), initialC, mask));
        this.mask = mask;
        this.weights = weights;
    }

    public SRU(INDArray x, INDArray initialC, INDArray mask, SRUWeights sruWeights) {
        super(wrapFilterNull(x, sruWeights.getIWeights(), sruWeights.getIBias(), initialC, mask), null);
        // this.mask is an SDVariable: it only has meaning on the symbolic SameDiff construction
        // path (the SDVariable-based constructor above), where it is also the SDVariable actually
        // wired into this op's inputs. On this eager/INDArray path the mask (if any) is already
        // passed straight into the op's INDArray inputs via wrapFilterNull above, so there is no
        // SDVariable to store here. The previous `(SDVariable) mask` cast threw
        // ClassCastException on every non-null (INDArray) mask, making this constructor unusable
        // with a mask at all -- e.g. from the generated NDRNN#sru(INDArray, INDArray, INDArray,
        // SRUWeights) facade.
        this.weights = sruWeights;
    }

    public SRU(INDArray x, INDArray initialC, SRUWeights sruWeights) {
        super(wrapFilterNull(x, sruWeights.getIWeights(), sruWeights.getIBias(), initialC), null);
        this.weights = sruWeights;
    }

    @Override
    public List<DataType> calculateOutputDataTypes(List<DataType> inputDataTypes) {
        // SRU outputs: h (cell outputs) and c (cell states), both of the join of the floating types of x, the
        // weights, the biases, the initial state and the optional dropout mask. Native converts each of them to it
        Preconditions.checkState(inputDataTypes != null && !inputDataTypes.isEmpty(),
                "Expected at least 1 input to SRU, got %s", inputDataTypes);
        DataType dt = ValueInputDataTypes.joinOfFloating(inputDataTypes);
        return Arrays.asList(dt, dt);
    }

    @Override
    public String opName() {
        return "sru";
    }

    @Override
    public List<SDVariable> doDiff(List<SDVariable> grads) {
        SDVariable gradH = grads.get(0);
        // sru_bp's inGradCt input accepts the full per-timestep cotangent of this op's second
        // output c [bS, inSize, time] (rank 3), not just the cotangent of the last time step.
        // Passing the whole, un-sliced grads.get(1) through lets sru_bp fold each time step's
        // own external contribution into its backward cell-state accumulator -- a graph that
        // consumes c at an interior time step (e.g. c.get(all(), all(), point(k)).sum()) gets
        // a correct dL/dx, dL/dw, dL/db and dL/dc0 instead of having that cotangent silently
        // dropped. If c is not consumed downstream at all, SameDiff supplies an all-zero
        // cotangent for it here, so this is naturally a no-op in that case.
        SDVariable gradC = grads.get(1);
        List<SDVariable> result = new ArrayList<>(Arrays.asList(
                new SRUBp(sameDiff, this, gradH, gradC).outputVariables()));
        // The optional mask has no gradient -- it's a fixed dropout pattern, not a learnable
        // input. Match GRU.doDiff's convention of returning an explicit zero rather than no
        // entry at all for a trailing non-differentiable input.
        if (args().length > 4) {
            result.add(sameDiff.zerosLike(arg(4)));
        }
        return result;
    }


    @Override
    public String onnxName() {
        throw new NoOpNameFoundException("No onnx op name for " + opName());
    }

    @Override
    public String tensorflowName() {
        throw new NoOpNameFoundException("No tensorflow op name for " + opName());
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
