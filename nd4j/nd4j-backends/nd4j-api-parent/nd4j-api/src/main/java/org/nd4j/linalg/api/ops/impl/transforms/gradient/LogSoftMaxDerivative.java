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

package org.nd4j.linalg.api.ops.impl.transforms.gradient;


import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.common.base.Preconditions;
import org.nd4j.imports.NoOpNameFoundException;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.api.ops.ValueInputDataTypes;

import java.util.Arrays;
import java.util.Collections;
import java.util.List;

/**
 *
 */
public class LogSoftMaxDerivative extends DynamicCustomOp {
    public LogSoftMaxDerivative(SameDiff sameDiff, SDVariable in, SDVariable gradO, SDVariable softmaxOut) {
        super(sameDiff, new SDVariable[]{in, gradO,softmaxOut});
    }

    public LogSoftMaxDerivative() {
    }

    public LogSoftMaxDerivative(INDArray in, INDArray gradO, INDArray out, INDArray softmaxOut) {
        super(null, new INDArray[]{in, gradO,softmaxOut}, new INDArray[]{out});
    }

    public LogSoftMaxDerivative(SameDiff sameDiff, SDVariable arg, SDVariable wrt, SDVariable softmaxOut, int dimension) {
        this(sameDiff, arg, wrt, softmaxOut);
        this.addIArgument(dimension);
    }

    /**
     * The opName of this operation
     *
     * @return the opName of this operation
     */
    @Override
    public String opName() {
        return "log_softmax_bp";
    }


    @Override
    public String onnxName() {
        throw new NoOpNameFoundException("No onnx op opName found for " +  opName());
    }

    @Override
    public String tensorflowName() {
        throw new NoOpNameFoundException("No tensorflow op opName found for " +  opName());
    }



    /**
     * log_softmax_bp(x, dy, softmaxOut) computes z = dy - s*R, s = softmax(x, dim) RECOMPUTED
     * from x (native never reads the softmaxOut argument - see logSoftmax.cpp), R = sum_axis(dy).
     * Writing Q = sum_axis(g*s) for upstream g: dL/ddy = g - Q (dz_i/ddy_k = delta_ik - s_i, no
     * dependence on which k since R sums dy uniformly) and dL/dx = -R*s*(g-Q) (via the standard
     * softmax Jacobian ds_i/dx_j = s_i*(delta_ij-s_j), since R does not depend on x). The unused
     * softmaxOut argument gets a zero gradient.
     */
    @Override
    public List<SDVariable> doDiff(List<SDVariable> i_v) {
        SDVariable x = arg(0);
        SDVariable dy = arg(1);
        SDVariable softmaxOutArg = arg(2);
        SDVariable g = i_v.get(0);
        int dim = numIArguments() > 0 ? getIArgument(0).intValue() : -1;

        SDVariable s = sameDiff.nn().softmax(x, dim);
        SDVariable r = dy.sum(true, dim);
        SDVariable q = g.mul(s).sum(true, dim);

        SDVariable dLddy = g.sub(q);
        SDVariable dLdx = r.mul(s).mul(dLddy).mul(-1.0);
        SDVariable dLdSoftmaxOutArg = sameDiff.zerosLike(softmaxOutArg);
        return Arrays.asList(dLdx, dLddy, dLdSoftmaxOutArg);
    }

    @Override
    public List<DataType> calculateOutputDataTypes(List<DataType> inTypes) {
        // The gradient has a floating input's own type; beside a non-floating input it has the incoming gradient's
        // floating type, and native converts both to it (logSoftmax.cpp). The softmax output argument is never read
        // and takes no part.
        List<DataType> valueInputs = inTypes.subList(0, Math.min(2, inTypes.size()));
        return Collections.singletonList(ValueInputDataTypes.keyedOrJoinOfFloating(inTypes.get(0), valueInputs));
    }
}
