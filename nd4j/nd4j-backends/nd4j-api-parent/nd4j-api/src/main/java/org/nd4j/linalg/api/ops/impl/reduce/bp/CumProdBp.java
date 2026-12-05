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

package org.nd4j.linalg.api.ops.impl.reduce.bp;

import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.common.base.Preconditions;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.impl.transforms.custom.CumProd;
import org.nd4j.linalg.api.ops.impl.transforms.custom.JoinedFloatingOutputType;

import java.util.Arrays;
import java.util.Collections;
import java.util.List;


public class CumProdBp extends BaseReductionBp {

    private boolean exclusive;
    private boolean reverse;

    public CumProdBp(SameDiff sameDiff, SDVariable origInput, SDVariable gradAtOutput, boolean exclusive, boolean reverse, long... axis) {
        super(sameDiff, origInput, gradAtOutput, false, axis);
        this.exclusive = exclusive;
        this.reverse = reverse;

        iArguments.clear();
        tArguments.clear();
        addArgs();
    }

    public CumProdBp(INDArray origInput, INDArray gradAtOutput, INDArray output, boolean exclusive, boolean reverse, long... axis){
        super(origInput, gradAtOutput, output, false, axis);
        this.exclusive = exclusive;
        this.reverse = reverse;

        iArguments.clear();
        tArguments.clear();
        addArgs();
    }


    public CumProdBp(SameDiff sameDiff, SDVariable origInput, SDVariable gradAtOutput, boolean keepDims, boolean exclusive, boolean reverse, long... dimensions) {
        super(sameDiff, origInput, gradAtOutput, keepDims, dimensions);
        this.exclusive = exclusive;
        this.reverse = reverse;
        addArgs();

    }

    public CumProdBp(SameDiff sameDiff, SDVariable origInput1, SDVariable origInput2, SDVariable gradAtOutput, boolean keepDims, boolean exclusive, boolean reverse, long... dimensions) {
        super(sameDiff, origInput1, origInput2, gradAtOutput, keepDims, dimensions);
        this.exclusive = exclusive;
        this.reverse = reverse;
        addArgs();
    }

    public CumProdBp(INDArray origInput, INDArray gradAtOutput, INDArray output, boolean keepDims, boolean exclusive, boolean reverse, long... dimensions) {
        super(origInput, gradAtOutput, output, keepDims, dimensions);
        this.exclusive = exclusive;
        this.reverse = reverse;
        addArgs();
    }

    public CumProdBp(INDArray origInput1, INDArray origInput2, INDArray gradAtOutput, INDArray output, boolean keepDims, boolean exclusive, boolean reverse, long... dimensions) {
        super(origInput1, origInput2, gradAtOutput, output, keepDims, dimensions);
        this.exclusive = exclusive;
        this.reverse = reverse;
        addArgs();
    }

    public CumProdBp(INDArray origInput1, INDArray origInput2, INDArray gradAtOutput, INDArray output1, INDArray output2, boolean keepDims, boolean exclusive, boolean reverse, long... dimensions) {
        super(origInput1, origInput2, gradAtOutput, output1, output2, keepDims, dimensions);
        this.exclusive = exclusive;
        this.reverse = reverse;
        addArgs();
    }

    public CumProdBp(INDArray origInput, INDArray gradAtOutput, INDArray output, boolean keepDims, INDArray dimensions, boolean exclusive, boolean reverse) {
        super(origInput, dimensions, gradAtOutput, output, keepDims, (long[]) null);
        this.exclusive = exclusive;
        this.reverse = reverse;
        addArgs();
    }

    public CumProdBp(SameDiff sameDiff, SDVariable origInput, SDVariable gradAtOutput, boolean keepDims, SDVariable dimensions, boolean exclusive, boolean reverse) {
        super(sameDiff, origInput, dimensions, gradAtOutput, keepDims, (long[]) null);
        this.exclusive = exclusive;
        this.reverse = reverse;
        addArgs();
    }

    public CumProdBp(){}

    @Override
    public int getNumOutputs() {
        if (args().length == 2)
            return 1;
        else
            return 2;
    }


    @Override
    protected void addArgs(){
        addIArgument(exclusive ? 1 : 0);
        addIArgument(reverse ? 1 : 0);
        if(dimensions != null && dimensions.length > 0){
            addIArgument(dimensions);
        }
    }

    /** Scan integer arguments are exclusive, reverse, then axes, with no keepDims flag. */
    @Override
    public void configureFromArguments() {
        if (iArguments.size() >= 2) {
            exclusive = iArguments.get(0) != 0;
            reverse = iArguments.get(1) != 0;
            dimensions = iArguments.subList(2, iArguments.size()).stream().mapToLong(Long::longValue).toArray();
        }
    }

    @Override
    public List<DataType> calculateOutputDataTypes(List<DataType> dataTypes) {
        // Native cumprod_bp is a division-free P*S composition, exact in any ring (an integer gradient wraps modulo
        // 2^w), and admits any x. dL/dx keeps a floating x's type and otherwise takes the join of x and the gradient
        // at the output (operand_gradient_type.h), the type the op computes in, so a FLOAT gradient beside an integer
        // or boolean x is not truncated.
        Preconditions.checkState(dataTypes != null && (dataTypes.size() == 2 || dataTypes.size() == 3),
                "Expected the input, an optional axes tensor and the gradient at the output for %s, got %s", getClass(), dataTypes);
        DataType upstream = dataTypes.get(dataTypes.size() - 1);
        Preconditions.checkState(upstream.isNumerical(), "The gradient at the output must be a numerical type, got %s", upstream);
        DataType gradient = JoinedFloatingOutputType.operandGradientOf(dataTypes.get(0), upstream);
        if (dataTypes.size() == 3) {
            // (input, axis, gradient): gradients for the input and for the (discrete) axis
            return Arrays.asList(gradient, dataTypes.get(1));
        }
        return Collections.singletonList(gradient);
    }

    @Override
    protected boolean hasDynamicDimensions() {
        return args().length == 3 && arg(1).dataType().isIntType();
    }

    @Override
    protected SDVariable dynamicDimensionsArg() {
        return arg(1);
    }

    @Override
    public String opName() {
        return "cumprod_bp";
    }

    /**
     * The native BP factors as z=P*S: P is the exclusive prefix product and S is
     * cumprod_bp_scan(x,g,exclusive,reverse). For upstream u, let
     * G=scan(x,u*S,true,reverse) and H=scan(x,u*P,true,!reverse).
     * The product rule gives dx=P*G+S*H. The scan adjoint gives dg=H for exclusive
     * products, otherwise dg=u*P+x*H. All terms are polynomial, including at zeros.
     */
    @Override
    public List<SDVariable> doDiff(List<SDVariable> grad) {
        SDVariable x = arg(0);
        boolean dynamic = hasDynamicDimensions();
        SDVariable g = dynamic ? arg(2) : arg(1);
        SDVariable u = grad.get(0);

        SDVariable prefixExcl = dynamic
                ? new CumProd(sameDiff, x, dynamicDimensionsArg(), true, reverse).outputVariable()
                : sameDiff.cumprod(x, true, reverse, dimensions);
        SDVariable s = dynamic
                ? new CumProdBpScan(sameDiff, x, dynamicDimensionsArg(), g, exclusive, reverse).outputVariable()
                : new CumProdBpScan(sameDiff, x, g, exclusive, reverse, dimensions).outputVariable();

        SDVariable gTerm = dynamic
                ? new CumProdBpScan(sameDiff, x, dynamicDimensionsArg(), u.mul(s), true, reverse).outputVariable()
                : new CumProdBpScan(sameDiff, x, u.mul(s), true, reverse, dimensions).outputVariable();
        SDVariable hTerm = dynamic
                ? new CumProdBpScan(sameDiff, x, dynamicDimensionsArg(), u.mul(prefixExcl), true, !reverse).outputVariable()
                : new CumProdBpScan(sameDiff, x, u.mul(prefixExcl), true, !reverse, dimensions).outputVariable();
        SDVariable dLdx = prefixExcl.mul(gTerm).add(s.mul(hTerm));
        SDVariable dLdg = exclusive ? hTerm : u.mul(prefixExcl).add(x.mul(hTerm));

        return dynamic
                ? Arrays.asList(dLdx, sameDiff.zerosLike(dynamicDimensionsArg()), dLdg)
                : Arrays.asList(dLdx, dLdg);
    }
}
