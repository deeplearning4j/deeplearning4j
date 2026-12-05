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
package org.nd4j.linalg.api.ops.custom;

import lombok.NonNull;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.common.base.Preconditions;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;

import java.util.Arrays;
import java.util.Collections;
import java.util.List;

public class AdjustSaturation extends DynamicCustomOp {

    public AdjustSaturation() {}

    public AdjustSaturation(@NonNull INDArray in, double factor, INDArray out) {
        this(in, factor);
        if (out != null) {
            outputArguments.add(out);
        }
    }

    public AdjustSaturation(@NonNull INDArray in, double factor) {
        Preconditions.checkArgument(in.rank() >= 3,
                "AdjustSaturation: op expects rank of input array to be >= 3, but got %s instead", in.rank());
        inputArguments.add(in);

        addTArgument(factor);
    }

    public AdjustSaturation(@NonNull SameDiff sameDiff, @NonNull SDVariable in, @NonNull SDVariable factor) {
        super(sameDiff, new SDVariable[]{in, factor});
    }

    public AdjustSaturation(@NonNull SameDiff sameDiff, @NonNull SDVariable in, double factor) {
        super(sameDiff, new SDVariable[]{in});
        addTArgument(factor);
    }

    @Override
    public String opName() {
        return "adjust_saturation";
    }

    @Override
    public List<SDVariable> doDiff(List<SDVariable> gradients) {
        int axis = numIArguments() > 0 ? getIArgument(0).intValue() : -1;
        SDVariable hsv = ColorGradientSupport.rgbToHsv(sameDiff, arg(0), axis);
        SDVariable h = ColorGradientSupport.channel(sameDiff, hsv, axis, 0);
        SDVariable s = ColorGradientSupport.channel(sameDiff, hsv, axis, 1);
        SDVariable v = ColorGradientSupport.channel(sameDiff, hsv, axis, 2);
        SDVariable factor = args().length > 1 ? arg(1) : sameDiff.constant(getTArgument(0)).castTo(arg().dataType());
        SDVariable scaled = s.mul(factor);
        SDVariable clipped = sameDiff.math().min(sameDiff.math().max(scaled, sameDiff.zerosLike(scaled)),
                sameDiff.onesLike(scaled));
        SDVariable active = scaled.gte(0).castTo(arg().dataType()).mul(scaled.lte(1).castTo(arg().dataType()));
        SDVariable dhsv = ColorGradientSupport.hsvVjp(sameDiff, sameDiff.concat(axis, h, clipped, v), gradients.get(0), axis);
        SDVariable ds = ColorGradientSupport.channel(sameDiff, dhsv, axis, 1).mul(active);
        SDVariable original = sameDiff.concat(axis, ColorGradientSupport.channel(sameDiff, dhsv, axis, 0),
                ds.mul(factor), ColorGradientSupport.channel(sameDiff, dhsv, axis, 2));
        SDVariable dx = ColorGradientSupport.rgbVjp(sameDiff, arg(0), original, axis);
        if (args().length == 1) return Collections.singletonList(dx);
        return Arrays.asList(dx, sameDiff.reshape(ds.mul(s).sum(), sameDiff.shape(arg(1))));
    }

    @Override
    public String tensorflowName() {
        return "AdjustSaturation";
    }

    @Override
    public List<DataType> calculateOutputDataTypes(List<DataType> inputDataTypes){
        int n = args().length;
        Preconditions.checkState(inputDataTypes != null && inputDataTypes.size() == n, "Expected %s input data types for %s, got %s", n, getClass(), inputDataTypes);
        return Collections.singletonList(inputDataTypes.get(0));
    }
}
