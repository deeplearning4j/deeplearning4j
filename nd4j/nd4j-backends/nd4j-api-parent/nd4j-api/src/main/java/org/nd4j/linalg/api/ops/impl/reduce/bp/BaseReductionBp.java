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

import lombok.NoArgsConstructor;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.common.base.Preconditions;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.api.ops.impl.reduce.same.Max;
import org.nd4j.linalg.api.ops.impl.reduce.same.Min;
import org.nd4j.linalg.api.ops.impl.transforms.custom.CumProd;

import java.util.Arrays;
import java.util.Collections;
import java.util.List;


@NoArgsConstructor
public abstract class BaseReductionBp extends DynamicCustomOp {

    protected boolean keepDims;
    protected long[] dimensions = new long[0];

    /**
     *
     * @param origInput    Pre-reduced input
     * @param gradAtOutput Gradient at the output
     * @param keepDims     If true: reduction dimensions were kept
     * @param dimensions   Dimensions to reduce. May be null
     */
    public BaseReductionBp(SameDiff sameDiff, SDVariable origInput, SDVariable gradAtOutput, boolean keepDims, long... dimensions) {
        super(null, sameDiff, new SDVariable[]{origInput, gradAtOutput}, false);
        this.keepDims = keepDims;
        this.dimensions = dimensions == null ? new long[0] : dimensions;
    }

    /**
     *
     * @param origInput1   Pre-reduced input 1
     * @param origInput2   Pre-reduced input 2
     * @param gradAtOutput Gradient at the output
     * @param keepDims     If true: reduction dimensions were kept
     * @param dimensions   Dimensions to reduce. May be null
     */
    public BaseReductionBp(SameDiff sameDiff, SDVariable origInput1, SDVariable origInput2, SDVariable gradAtOutput, boolean keepDims, long... dimensions) {
        super(null, sameDiff, new SDVariable[]{origInput1, origInput2, gradAtOutput}, false);
        this.keepDims = keepDims;
        this.dimensions = dimensions == null ? new long[0] : dimensions;
    }

    /**
     *
     * @param origInput    Pre-reduced input
     * @param gradAtOutput Gradient at the output
     * @param output       Output array - i.e., gradient at the input to the reduction function
     * @param keepDims     If true: reduction dimensions were kept
     * @param dimensions   Dimensions to reduce. May be null
     */
    public BaseReductionBp(INDArray origInput, INDArray gradAtOutput, INDArray output, boolean keepDims, long... dimensions) {
        super(null, new INDArray[]{origInput, gradAtOutput}, (output == null ? null : new INDArray[]{output}));
        this.keepDims = keepDims;
        this.dimensions = dimensions == null ? new long[0] : dimensions;
    }

    /**
     *
     * @param origInput1   Pre-reduced input1
     * @param origInput2   Pre-reduced input2
     * @param gradAtOutput Gradient at the output
     * @param output       Output array - i.e., gradient at the input to the reduction function
     * @param keepDims     If true: reduction dimensions were kept
     * @param dimensions   Dimensions to reduce. May be null
     */
    public BaseReductionBp(INDArray origInput1, INDArray origInput2, INDArray gradAtOutput, INDArray output, boolean keepDims, long... dimensions){
        super(null, new INDArray[]{origInput1, origInput2, gradAtOutput}, (output == null ? null : new INDArray[]{output}));
        this.keepDims = keepDims;
        this.dimensions = dimensions == null ? new long[0] : dimensions;
    }

    public BaseReductionBp(INDArray origInput1, INDArray origInput2, INDArray gradAtOutput, INDArray output1, INDArray output2, boolean keepDims, long... dimensions){
        super(null, new INDArray[]{origInput1, origInput2, gradAtOutput}, new INDArray[]{output1, output2});
        this.keepDims = keepDims;
        this.dimensions = dimensions == null ? new long[0] : dimensions;
    }

    public BaseReductionBp(INDArray origInput, INDArray gradAtOutput, INDArray output, boolean keepDims, INDArray dimensions) {
        super(null,new INDArray[]{origInput,gradAtOutput,dimensions},new INDArray[]{output});
        this.keepDims = keepDims;
    }

    public BaseReductionBp(SameDiff sameDiff, SDVariable origInput, SDVariable gradAtOutput, boolean keepDims, SDVariable dimensions) {
        super(null,sameDiff,new SDVariable[]{origInput,gradAtOutput,dimensions},false);
        this.keepDims = keepDims;
    }

    protected void addArgs() {
        addBArgument(keepDims);
        if(dimensions != null && dimensions.length > 0) {
            // Integer.MAX_VALUE is a sentinel for "full array" reduction - don't pass it as a dimension arg.
            // -1 means "last axis" (NumPy convention) and must be passed so C++ can resolve it correctly.
            if(dimensions.length != 1 || dimensions[0] != Integer.MAX_VALUE) {
                addIArgument(dimensions);
            }
        }
    }

    /** Restores static axes and keepDims from the native reduction argument layout. */
    @Override
    public void configureFromArguments() {
        dimensions = iArguments.stream().mapToLong(Long::longValue).toArray();
        keepDims = !bArguments.isEmpty() && bArguments.get(0);
    }

    public abstract String opName();

    /**
     * Reshape {@code gradAtOutput} (its real, possibly keepDims=false shape) up to the keepDims=true
     * shape of {@code keepDimsTrueTemplate}, so it broadcasts correctly element-wise against the
     * pre-reduced input regardless of which axes were reduced. A no-op when keepDims is already true.
     */
    protected SDVariable expandGradOutput(SDVariable gradAtOutput, SDVariable keepDimsTrueTemplate) {
        return keepDims ? gradAtOutput : gradAtOutput.reshape(keepDimsTrueTemplate.shape());
    }

    /**
     * Reshape a keepDims=true-shaped reduction result down to gradAtOutput's real (declared) shape.
     * A no-op when keepDims is already true.
     */
    protected SDVariable collapseToGradOutputShape(SDVariable keepDimsTrueResult, SDVariable gradAtOutput) {
        return keepDims ? keepDimsTrueResult : keepDimsTrueResult.reshape(gradAtOutput.shape());
    }

    /**
     * True when the reduction axes arrive as a runtime integer tensor: the axes-input constructors
     * append it as arg(2) after {origInput, gradAtOutput}. The two-input forms
     * {origInput1, origInput2, gradAtOutput} also have three args, but their third is the floating
     * gradient. A null static {@code dimensions} means "reduce every axis" (the forward reductions
     * pass null for a full reduction), never a runtime axes tensor.
     */
    protected boolean hasDynamicDimensions() {
        SDVariable[] args = args();
        return args.length == 3 && args[2].dataType().isIntType();
    }

    /**
     * The runtime axes tensor, valid only when {@link #hasDynamicDimensions()} is true. Always arg(2):
     * the single-input dynamic constructor is {@code (sameDiff, origInput, gradAtOutput, keepDims, dimensions)}.
     */
    protected SDVariable dynamicDimensionsArg() {
        return arg(2);
    }

    /**
     * Wraps double-backprop gradients {@code (dL/dx, dL/d(gradAtOutput))}, appending a zero gradient
     * for the non-differentiable runtime axes tensor when {@link #hasDynamicDimensions()} is true.
     */
    protected List<SDVariable> wrapBpDiffResult(SDVariable dLdx, SDVariable dLdGradOutput) {
        if (hasDynamicDimensions()) {
            return Arrays.asList(dLdx, dLdGradOutput, sameDiff.zerosLike(dynamicDimensionsArg()));
        }
        return Arrays.asList(dLdx, dLdGradOutput);
    }

    /** sum(in, dims) that works with either static long[] dimensions or a runtime axes tensor. */
    protected SDVariable reduceSum(SDVariable in, boolean keepDimsForReduce) {
        return hasDynamicDimensions()
                ? sameDiff.math().sum(in, dynamicDimensionsArg(), keepDimsForReduce)
                : in.sum(keepDimsForReduce, dimensions);
    }

    /** mean(in, dims) that works with either static long[] dimensions or a runtime axes tensor. */
    protected SDVariable reduceMean(SDVariable in, boolean keepDimsForReduce) {
        return hasDynamicDimensions()
                ? sameDiff.mean(in, dynamicDimensionsArg(), keepDimsForReduce)
                : in.mean(keepDimsForReduce, dimensions);
    }

    /** prod(in, dims) that works with either static long[] dimensions or a runtime axes tensor. */
    protected SDVariable reduceProd(SDVariable in, boolean keepDimsForReduce) {
        return hasDynamicDimensions()
                ? sameDiff.math().prod(in, dynamicDimensionsArg(), keepDimsForReduce)
                : in.prod(keepDimsForReduce, dimensions);
    }

    /**
     * max(in, dims) that works with either static long[] dimensions or a runtime axes tensor. No
     * SDVariable-dimensions convenience method exists for max, so the dynamic branch constructs the
     * forward op directly - the same op class the static branch's {@code in.max(...)} delegates to.
     */
    protected SDVariable reduceMax(SDVariable in, boolean keepDimsForReduce) {
        return hasDynamicDimensions()
                ? new Max(sameDiff, in, dynamicDimensionsArg(), keepDimsForReduce).outputVariable()
                : in.max(keepDimsForReduce, dimensions);
    }

    /** min(in, dims) that works with either static long[] dimensions or a runtime axes tensor. */
    protected SDVariable reduceMin(SDVariable in, boolean keepDimsForReduce) {
        return hasDynamicDimensions()
                ? new Min(sameDiff, in, dynamicDimensionsArg(), keepDimsForReduce).outputVariable()
                : in.min(keepDimsForReduce, dimensions);
    }

    /** norm2(in, dims) that works with either static long[] dimensions or a runtime axes tensor. */
    protected SDVariable reduceNorm2(SDVariable in, boolean keepDimsForReduce) {
        return hasDynamicDimensions()
                ? sameDiff.math().norm2(in, dynamicDimensionsArg(), keepDimsForReduce)
                : in.norm2(keepDimsForReduce, dimensions);
    }

    /**
     * Exclusive cumulative product of {@code in} along the reduction group, in forward
     * ({@code reverse=false}) or reverse scan order, for either static long[] dimensions or a
     * runtime axes tensor. The native {@code cumprod} op natively supports a multi-axis group
     * (it shares the same TAD-based {@code prefix()} helper the reduction ops use), so a static
     * {@code dimensions} array with more than one axis is already handled correctly below without
     * any extra flattening. The one case {@code cumprod} cannot resolve itself is the
     * "full array reduction" convention used by {@link #dimensions}: an empty array or the
     * {@code Integer.MAX_VALUE} sentinel (see {@link #addArgs()}) means "every axis is one group",
     * which {@code cumprod} has no way to express as an axis list, so that case is handled by
     * flattening to rank 1, scanning axis 0, then reshaping back to the (dynamic) input shape.
     */
    protected SDVariable cumulativeExclusiveProd(SDVariable in, boolean reverse) {
        if (hasDynamicDimensions()) {
            return new CumProd(sameDiff, in, dynamicDimensionsArg(), true, reverse).outputVariable();
        }
        boolean fullReduction = dimensions == null || dimensions.length == 0
                || (dimensions.length == 1 && dimensions[0] == Integer.MAX_VALUE);
        if (fullReduction) {
            SDVariable flat = sameDiff.reshape(in, -1);
            SDVariable scanned = sameDiff.cumprod(flat, true, reverse, 0);
            return sameDiff.reshape(scanned, in.shape());
        }
        return sameDiff.cumprod(in, true, reverse, dimensions);
    }

    /** Adjoint of an exclusive product scan over the same reduction groups. */
    protected SDVariable cumulativeExclusiveProdBp(SDVariable in, SDVariable upstream, boolean reverse) {
        if (hasDynamicDimensions()) {
            return new CumProdBp(sameDiff, in, dynamicDimensionsArg(), upstream, false, true, reverse)
                    .outputVariable();
        }
        boolean fullReduction = dimensions == null || dimensions.length == 0
                || (dimensions.length == 1 && dimensions[0] == Integer.MAX_VALUE);
        if (fullReduction) {
            SDVariable flat = sameDiff.reshape(in, -1);
            SDVariable flatUpstream = sameDiff.reshape(upstream, -1);
            SDVariable adjoint = new CumProdBp(sameDiff, flat, flatUpstream, true, reverse, 0L)
                    .outputVariable();
            return sameDiff.reshape(adjoint, in.shape());
        }
        return new CumProdBp(sameDiff, in, upstream, true, reverse, dimensions).outputVariable();
    }

    @Override
    public List<DataType> calculateOutputDataTypes(List<DataType> dataTypes) {
        //Reduction backprop ops: expect 2 inputs... the original input, and the gradient at the outputs
        //For example, for y=mean(x), inputs to ReduceMeanBp are x and dL/dy; output is dL/dx
        //Now, we expect gradient dL/dx datatype to be same as x - which resticts us to real-valued x input
        //i.e., 'gradient' of integer or boolean isn't defined
        Preconditions.checkState(dataTypes != null && (dataTypes.size() == 2 || (dataTypes.size() == 3 && dataTypes.get(2).isIntType())),
                "Expected the input and the gradient at the output, plus an optional integer axes tensor, for %s, got input %s", getClass(), dataTypes);
        Preconditions.checkState(dataTypes.get(0).isFPType(), "First input must be a floating point type, got %s", dataTypes.get(0));
        Preconditions.checkState(dataTypes.get(1).isFPType(), "Second input (gradient at reduction output) must be a floating point type, got %s", dataTypes.get(1));
        return Collections.singletonList(dataTypes.get(0));
    }

}
