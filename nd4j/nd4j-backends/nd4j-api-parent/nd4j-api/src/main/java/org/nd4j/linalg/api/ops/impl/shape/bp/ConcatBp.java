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

package org.nd4j.linalg.api.ops.impl.shape.bp;

import lombok.NonNull;
import lombok.extern.slf4j.Slf4j;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.common.base.Preconditions;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.api.ops.Op;
import org.nd4j.linalg.api.ops.impl.shape.Concat;
import org.nd4j.linalg.api.ops.impl.transforms.custom.JoinedFloatingOutputType;

import java.util.*;

@Slf4j
public class ConcatBp extends DynamicCustomOp {
    private int concatDimension;
    private boolean dynamicAxis;

    public ConcatBp(){

    }

    /**
     *
     * @param sameDiff
     * @param concatDimension
     * @param inputsAndGrad     Original inputs, followed by output gradient
     */
    public ConcatBp(@NonNull SameDiff sameDiff, int concatDimension, @NonNull SDVariable... inputsAndGrad){
        super(null, sameDiff, inputsAndGrad);
        addIArgument(concatDimension);
        this.concatDimension = concatDimension;
    }

    /**
     *
     * @param sameDiff       SameDiff instance
     * @param inputsGradAxis Inputs, gradient array, and axis
     */
    public ConcatBp(@NonNull SameDiff sameDiff, @NonNull SDVariable... inputsGradAxis){
        super(null, sameDiff, inputsGradAxis);
        Preconditions.checkState(inputsGradAxis[inputsGradAxis.length-1].dataType().isIntType(),
                "When using this constructor, the last input must be an integer array (for the axis)");
        addBArgument(true);     //Last argument
        this.dynamicAxis = true;
    }

    @Override
    public void configureFromArguments() {
        super.configureFromArguments();
        // A deserialized op carries only its arguments: bArg(0) marks the trailing axis input and
        // iArg(0) is the static axis.
        if (!bArguments.isEmpty() && bArguments.get(0)) {
            this.dynamicAxis = true;
        } else if (!iArguments.isEmpty()) {
            this.concatDimension = iArguments.get(0).intValue();
        }
    }

    @Override
    public String opName() {
        return "concat_bp";
    }

    @Override
    public Op.Type opType() {
        return Op.Type.CUSTOM;
    }

    @Override
    public int getNumOutputs(){
        return args().length - 1 - (dynamicAxis ? 1 : 0);
    }

    @Override
    public List<DataType> calculateOutputDataTypes(List<DataType> dataTypes){
        SDVariable[] args = args();
        Preconditions.checkState(dataTypes.size() == args.length, "Expected list with exactly %s datatypes (original inputs + gradient), got %s", args.length, dataTypes);
        // Gradient i is a slice of the gradient input (position n), the only value input. It keeps original input i's
        // type whenever that type is floating; an integer or boolean input's gradient takes the gradient input's joined
        // floating type (native concat_bp's shape function, widened_gradient_operands.h).
        int n = getNumOutputs();
        List<DataType> gradient = Collections.singletonList(dataTypes.get(n));
        List<DataType> out = new ArrayList<>(n);
        for( int i=0; i<n; i++){
            out.add(JoinedFloatingOutputType.gradientOf(dataTypes.get(i), gradient));
        }
        return out;
    }

    /**
     * concat_bp's own outputs are plain slices of the gradient (no input value is read: the native
     * shape-fn declares {@code setShapeValueInputs({})}), so the adjoint of that slicing is the
     * forward concat of the upstream gradients back together.
     */
    @Override
    public List<SDVariable> doDiff(List<SDVariable> i_v) {
        int n = getNumOutputs();
        SDVariable[] grads = new SDVariable[n];
        for (int i = 0; i < n; i++) {
            grads[i] = i_v.get(i);
        }
        SDVariable dGradOut;
        if (dynamicAxis) {
            //Axis is the trailing input to this op (not the static concatDimension field, which
            //is never set on this constructor path); concat the upstream gradients along that
            //same runtime axis.
            SDVariable axisVar = arg(args().length - 1);
            dGradOut = new Concat(sameDiff, axisVar, grads).outputVariable();
        } else {
            dGradOut = sameDiff.concat(concatDimension, grads);
        }
        List<SDVariable> ret = new ArrayList<>(args().length);
        for (int i = 0; i < n; i++) {
            ret.add(sameDiff.zerosLike(arg(i)));
        }
        ret.add(dGradOut);
        if (dynamicAxis) {
            ret.add(sameDiff.zerosLike(arg(args().length - 1)));
        }
        return ret;
    }
}
