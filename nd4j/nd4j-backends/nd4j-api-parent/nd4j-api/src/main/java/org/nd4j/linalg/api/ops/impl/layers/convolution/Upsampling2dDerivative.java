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

package org.nd4j.linalg.api.ops.impl.layers.convolution;

import lombok.extern.slf4j.Slf4j;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.common.base.Preconditions;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.api.ops.impl.transforms.custom.JoinedFloatingOutputType;

import java.util.Arrays;
import java.util.Collections;
import java.util.List;


/**
 * UpsamplingDerivative operation
 */
@Slf4j
public class Upsampling2dDerivative extends DynamicCustomOp {

    protected boolean nchw;

    // The upsample scale factors, mirrored from the forward Upsampling2d op that built this
    // instance (its own construction-time fields, not a tensor property) - used ONLY on the
    // Java side to build the second-order gradient's Upsampling2d call. Never passed to
    // addIArgument: the native upsampling2d_bp op reads a single integer argument, INT_ARG(0)
    // isNCHW, and derives the scale factors itself from the shapes of its real input/gradient
    // NDArrays at execution time. Handing it the scale factors first made it read scaleH as the
    // layout flag.
    protected Integer scaleH;
    protected Integer scaleW;

    public Upsampling2dDerivative() {}

    public Upsampling2dDerivative(SameDiff sameDiff, SDVariable input, SDVariable gradient, boolean nchw) {
        super(null, sameDiff, new SDVariable[]{input, gradient});
        this.nchw = nchw;
        addIArgument(nchw ? 1 : 0);
    }

    public Upsampling2dDerivative(SameDiff sameDiff, SDVariable input, SDVariable gradient, boolean nchw,
                                   int scaleH, int scaleW) {
        this(sameDiff, input, gradient, nchw);
        this.scaleH = scaleH;
        this.scaleW = scaleW;
    }

    @Override
    public void configureFromArguments() {
        if(iArguments.size() > 0)
            nchw = iArguments.get(0) != 0;
    }

    @Override
    public String opName() {
        return "upsampling2d_bp";
    }


    @Override
    public List<SDVariable> doDiff(List<SDVariable> f1) {
        SDVariable input = arg(0);
        SDVariable u = f1.get(0);

        // Derive replication factors from the same runtime shapes as the native sum-pool.
        SDVariable dGradient = UpsamplingBpMath.expand(sameDiff, u, input, arg(1), 4);
        SDVariable dInput = sameDiff.zerosLike(input);
        return Arrays.asList(dInput, dGradient);
    }

    @Override
    public List<DataType> calculateOutputDataTypes(List<DataType> inputDataTypes){
        Preconditions.checkState(inputDataTypes != null && inputDataTypes.size() == 2, "Expected 2 input data type for %s, got %s", getClass(), inputDataTypes);
        // gradI has gradO's type when it is floating (native's shape function; this used to answer the data's type,
        // which native never gave), and for an integer or bool gradO the joined floating type of the data and gradO.
        return Collections.singletonList(JoinedFloatingOutputType.gradientOf(inputDataTypes.get(1), inputDataTypes));
    }
}
