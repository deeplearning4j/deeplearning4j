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

import lombok.NoArgsConstructor;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.common.base.Preconditions;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.api.ops.impl.transforms.custom.JoinedFloatingOutputType;
import java.util.Arrays;
import java.util.Collections;
import java.util.List;

@NoArgsConstructor
public class Upsampling3dBp extends DynamicCustomOp {

    // The upsample scale factors, mirrored from the forward Upsampling3d op that built this
    // instance (its own construction-time fields, not a tensor property) - used ONLY on the
    // Java side to build the second-order gradient's Upsampling3d call. Never passed to
    // addIArgument: the native upsampling3d_bp op reads a single integer argument, INT_ARG(0)
    // isNCDHW, and derives the scale factors itself from the shapes of its real input/gradient
    // NDArrays at execution time - same constraint as Upsampling2dDerivative.
    protected Integer scaleD;
    protected Integer scaleH;
    protected Integer scaleW;

    public Upsampling3dBp(SameDiff sameDiff, SDVariable input, SDVariable grad0, boolean ncdhw) {
        super("upsampling3d_bp",sameDiff, new SDVariable[]{input, grad0});
        addIArgument(ncdhw ? 1 : 0);
    }

    public Upsampling3dBp(SameDiff sameDiff, SDVariable input, SDVariable grad0, boolean ncdhw,
                           int scaleD, int scaleH, int scaleW) {
        this(sameDiff, input, grad0, ncdhw);
        this.scaleD = scaleD;
        this.scaleH = scaleH;
        this.scaleW = scaleW;
    }






    @Override
    public String opName() {
        return "upsampling3d_bp";
    }

    @Override
    public List<SDVariable> doDiff(List<SDVariable> f1) {
        SDVariable input = arg(0);
        SDVariable u = f1.get(0);

        // Derive replication factors from the same runtime shapes as the native sum-pool.
        SDVariable dGrad0 = UpsamplingBpMath.expand(sameDiff, u, input, arg(1), 5);
        SDVariable dInput = sameDiff.zerosLike(input);
        return Arrays.asList(dInput, dGrad0);
    }



    @Override
    public List<DataType> calculateOutputDataTypes(List<DataType> inputDataTypes){
        Preconditions.checkState(inputDataTypes != null && inputDataTypes.size() == 2, "Expected 2 input data type for %s, got %s", getClass(), inputDataTypes);
        // gradI has gradO's type when it is floating (native's shape function; this used to answer the data's type,
        // which native never gave), and for an integer or bool gradO the joined floating type of the data and gradO.
        return Collections.singletonList(JoinedFloatingOutputType.gradientOf(inputDataTypes.get(1), inputDataTypes));
    }
}
