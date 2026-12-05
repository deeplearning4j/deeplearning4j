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
import org.nd4j.linalg.factory.Nd4j;

import java.util.Arrays;
import java.util.Collections;
import java.util.List;

public class AdjustContrast extends DynamicCustomOp {

    public AdjustContrast() {
        super();
    }

    public AdjustContrast(@NonNull INDArray in, double factor, INDArray out) {
        Preconditions.checkArgument(in.rank() >= 3,
                "AdjustContrast: op expects rank of input array to be >= 3, but got %s instead", in.rank());
        inputArguments.add(in);
        outputArguments.add(out);

        addTArgument(factor);
    }

    public AdjustContrast(@NonNull INDArray in, double factor) {
        this(in, factor, null);
    }

    public AdjustContrast(@NonNull SameDiff sameDiff, @NonNull SDVariable in, @NonNull SDVariable factor) {
        super(sameDiff, new SDVariable[]{in, factor});
    }

    public AdjustContrast(@NonNull SameDiff sameDiff, @NonNull SDVariable in, double factor) {
        super(sameDiff, new SDVariable[]{in});
        addTArgument(factor);
    }

    @Override
    public String opName() {
        return "adjust_contrast_v2";
    }

    @Override
    public List<SDVariable> doDiff(List<SDVariable> gradients) {
        SDVariable eps = gradients.get(0);
        SDVariable factor = args().length > 1 ? arg(1) : sameDiff.constant(getTArgument(0)).castTo(arg().dataType());
        SDVariable dx = eps.mul(factor).add(eps.mean(true, -3, -2).mul(factor.rsub(1)));
        if (args().length == 1) return Collections.singletonList(dx);
        SDVariable centered = arg(0).sub(arg(0).mean(true, -3, -2));
        return Arrays.asList(dx, sameDiff.reshape(eps.mul(centered).sum(), sameDiff.shape(arg(1))));
    }

    @Override
    public String[] tensorflowNames() {
        return new String[]{"AdjustContrast", "AdjustContrastv2"};
    }

    @Override
    public List<DataType> calculateOutputDataTypes(List<DataType> inputDataTypes) {
        int n = args().length;
        Preconditions.checkState(inputDataTypes != null && inputDataTypes.size() == n, "Expected %s input data types for %s, got %s", n, getClass(), inputDataTypes);
        // A floating image's own type; a non-floating image is converted to the default floating point type, which
        // the contrast is computed and returned in (adjust_contrast.cpp)
        DataType imageType = inputDataTypes.get(0);
        return Collections.singletonList(imageType.isFPType() ? imageType : Nd4j.defaultFloatingPointType());
    }
}