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

package org.nd4j.linalg.api.ops.impl.transforms.pairwise;

import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.imports.NoOpNameFoundException;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.BaseTransformSameOp;

import java.util.Arrays;
import java.util.List;

public class RelativeError extends BaseTransformSameOp {
    public RelativeError(SameDiff sameDiff, SDVariable i_v1, SDVariable i_v2) {
        super(sameDiff, i_v1, i_v2);
    }

    public RelativeError(SameDiff sameDiff, SDVariable i_v1, SDVariable i_v2, boolean inPlace) {
        super(sameDiff, i_v1, i_v2, inPlace);
    }

    public RelativeError(SameDiff sameDiff) {
        super(sameDiff);
    }

    public RelativeError(SameDiff sameDiff, SDVariable i_v, boolean inPlace) {
        super(sameDiff, i_v, inPlace);
    }

    public RelativeError() {
    }

    public RelativeError(INDArray x, INDArray y) {
        super(x, y, x);
    }

    public RelativeError(INDArray x, INDArray y, INDArray z) {
        super(x, y, z);
    }

    @Override
    public int opNum() {
        return 24;
    }

    @Override
    public String opName() {
        return "RelativeError";
    }

    @Override
    public String onnxName() {
        throw new NoOpNameFoundException("No onnx op name found for " + opName());
    }

    @Override
    public String tensorflowName() {
        throw new NoOpNameFoundException("No TensorFlow opName found for " + opName());
    }

    @Override
    public List<SDVariable> doDiff(List<SDVariable> i_v1) {
        // RelativeError(d1,d2) = sd_re(d1,d2) = |d1-d2| / (|d1|+|d2|), 0 when both are 0
        // (libnd4j/include/math/templatemath.h sd_re; legacy pairwise transform op 24). Quotient-rule
        // derivative away from the d1==d2 and d1==0/d2==0 kinks (a.e., like every other abs()-based op
        // in this codebase):
        //   diff = d1-d2, denom = |d1|+|d2|
        //   d/d1 = (sign(diff)*denom - |diff|*sign(d1)) / denom^2
        //   d/d2 = (-sign(diff)*denom - |diff|*sign(d2)) / denom^2
        SDVariable d1 = arg(0);
        SDVariable d2 = arg(1);
        SDVariable grad = i_v1.get(0);
        SDVariable diff = d1.sub(d2);
        SDVariable absDiff = sameDiff.math().abs(diff);
        SDVariable denom = sameDiff.math().abs(d1).add(sameDiff.math().abs(d2));
        SDVariable denomSq = denom.mul(denom);
        SDVariable signDiff = sameDiff.math().sign(diff);
        SDVariable dD1 = signDiff.mul(denom).sub(absDiff.mul(sameDiff.math().sign(d1))).div(denomSq);
        SDVariable dD2 = signDiff.mul(denom).mul(-1.0).sub(absDiff.mul(sameDiff.math().sign(d2))).div(denomSq);
        return Arrays.asList(grad.mul(dD1), grad.mul(dD2));
    }
}
