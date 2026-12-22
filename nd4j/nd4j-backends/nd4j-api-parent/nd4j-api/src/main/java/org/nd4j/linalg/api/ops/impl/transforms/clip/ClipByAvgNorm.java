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
package org.nd4j.linalg.api.ops.impl.transforms.clip;

import lombok.NoArgsConstructor;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.common.base.Preconditions;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.shade.guava.primitives.Longs;
import org.eclipse.deeplearning4j.nd4j.linalg.api.ops.impl.transforms.clip.ClipByAvgNormBp;

import java.util.Arrays;
import java.util.Collections;
import java.util.List;


@NoArgsConstructor
public class ClipByAvgNorm extends DynamicCustomOp {

    private double clipValue;


    public ClipByAvgNorm(SameDiff sameDiff, SDVariable x, double clipValue, long... dimensions) {
        super("clipbyavgnorm", sameDiff, new SDVariable[]{x});
        this.clipValue = clipValue;
        this.dimensions = dimensions;
        addIArgument(dimensions);
        addTArgument(clipValue);
    }

    /** The operand form (x, clip): the clip value is input 1, the axes the integer arguments (none: every axis). */
    public ClipByAvgNorm(SameDiff sameDiff, SDVariable x, SDVariable clipValue, long... dimensions) {
        super("clipbyavgnorm", sameDiff, new SDVariable[]{x, clipValue});
        this.dimensions = dimensions == null ? new long[0] : dimensions;
        addIArgument(this.dimensions);
    }

    public ClipByAvgNorm(INDArray in, double clipValue, long... dimensions){
        this(in, null, clipValue, dimensions);
    }

    public ClipByAvgNorm(INDArray in, INDArray out, double clipValue, long... dimensions){
        super("clipbyavgnorm", new INDArray[]{in}, wrapOrNull(out), Collections.singletonList(clipValue), dimensions);
    }

    @Override
    public String opName() {
        return "clipbyavgnorm";
    }



    /**
     * Restores the fields from the arguments: the integer ones are the dimensions (none: the whole array), the floating
     * point one the clip value. An op rebuilt from its serialized form (the gradient graph is built from such copies)
     * gets its arguments back but not these fields, and {@link #doDiff(List)} hands them to the backward op.
     */
    @Override
    public void configureFromArguments() {
        super.configureFromArguments();
        this.dimensions = Longs.toArray(iArguments);
        if (!tArguments.isEmpty()) {
            this.clipValue = tArguments.get(0);
        }
    }

    /**
     * The argument form (x; clip value and axes as arguments) hands its arguments to the backward op. The operand form
     * (x, clip) hands it the same clip operand: the native clipbyavgnorm_bp reads the clip value from its input 2, and
     * the axes are the integer arguments in both forms. The clip value then has a gradient of its own: where a tensor
     * is clipped, {@code z = x * clip / a} with {@code a = |x| / n > clip} (n the tensor's element count, as native's clip helper
     * averages the norm), so dz/dclip = x / a.
     */
    @Override
    public List<SDVariable> doDiff(List<SDVariable> grad) {
        long[] dims = dimensions == null ? new long[0] : dimensions;
        if (args().length == 1) {
            return new ClipByAvgNormBp(sameDiff, arg(), grad.get(0), clipValue, dims).outputs();
        }

        SDVariable x = arg(0);
        SDVariable clip = arg(1);
        SDVariable u = grad.get(0);
        SDVariable dLdx = new ClipByAvgNormBp(sameDiff, x, u, clip, dims).outputVariable();

        SDVariable norm = x.norm2(true, dims);
        SDVariable count = x.length().castTo(x.dataType()).div(norm.length().castTo(x.dataType()));
        SDVariable a = norm.div(count);
        SDVariable mask = a.gt(clip.castTo(x.dataType())).castTo(x.dataType());
        SDVariable dLdClip = mask.mul(u).mul(x).div(a).sum()
                .castTo(clip.dataType())
                .reshape(sameDiff.shape(clip));
        return Arrays.asList(dLdx, dLdClip);
    }

    /** x's type, for the argument form (x) and for the operand form (x, clip). */
    @Override
    public List<DataType> calculateOutputDataTypes(List<DataType> inputDataTypes){
        Preconditions.checkState(inputDataTypes != null && (inputDataTypes.size() == 1 || inputDataTypes.size() == 2),
                "Expected 1 or 2 input datatypes (x[, clip]) for %s, got %s", getClass(), inputDataTypes);
        return Collections.singletonList(inputDataTypes.get(0));
    }

}


