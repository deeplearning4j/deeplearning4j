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

public class BinaryMinimalRelativeError extends BaseTransformSameOp {
    private double thresholdRelative = 0.0;
    private double thresholdAbsolute = 0.0;

    {
        // The pairwise kernel reads params[0] = thresholdRelative and params[1] = thresholdAbsolute
        // (libnd4j/include/ops/ops.h BinaryMinimumAbsoluteRelativeError::op_logic(d1, d2, params)); a null
        // extraArgs is a null params, so every constructor (including the SameDiff ones) must supply them.
        this.extraArgs = new Object[] {thresholdRelative, thresholdAbsolute};
    }

    public BinaryMinimalRelativeError(SameDiff sameDiff, SDVariable i_v1, SDVariable i_v2) {
        super(sameDiff, i_v1, i_v2);
    }

    public BinaryMinimalRelativeError(SameDiff sameDiff, SDVariable i_v1, SDVariable i_v2, boolean inPlace) {
        super(sameDiff, i_v1, i_v2, inPlace);
    }

    /**
     * SameDiff counterpart of {@link #BinaryMinimalRelativeError(INDArray, INDArray, double, double)}: the output
     * is 1 where {@code sd_re(x, y) > thresholdRelative && |x - y| >= thresholdAbsolute} and 0 elsewhere.
     */
    public BinaryMinimalRelativeError(SameDiff sameDiff, SDVariable i_v1, SDVariable i_v2,
                                      double thresholdRelative, double thresholdAbsolute) {
        super(sameDiff, i_v1, i_v2);
        this.thresholdRelative = thresholdRelative;
        this.thresholdAbsolute = thresholdAbsolute;
        this.extraArgs = new Object[] {thresholdRelative, thresholdAbsolute};
    }

    public BinaryMinimalRelativeError(SameDiff sameDiff, SDVariable i_v, boolean inPlace) {
        super(sameDiff, i_v, inPlace);
    }

    public BinaryMinimalRelativeError() {
    }

    public BinaryMinimalRelativeError(INDArray x, INDArray y, INDArray z, double thresholdRelative, double thresholdAbsolute) {
        super(x, y, z);
        this.thresholdRelative = thresholdRelative;
        this.thresholdAbsolute = thresholdAbsolute;
        this.extraArgs = new Object[] {thresholdRelative, thresholdAbsolute};
    }

    public BinaryMinimalRelativeError(INDArray x, INDArray y, double thresholdRelative, double thresholdAbsolute) {
        super(x, y, x);
        this.thresholdRelative = thresholdRelative;
        this.thresholdAbsolute = thresholdAbsolute;
        this.extraArgs = new Object[] {thresholdRelative, thresholdAbsolute};
    }

    @Override
    public int opNum() {
        return 26;
    }

    @Override
    public String opName() {
        return "BinaryMinimalRelativeError";
    }

    @Override
    public String onnxName() {
        throw new NoOpNameFoundException("No  onnx opName found for " + opName());
    }

    @Override
    public String tensorflowName() {
        throw new NoOpNameFoundException("No  onnx opName found for " + opName());
    }


    @Override
    public List<SDVariable> doDiff(List<SDVariable> i_v1) {
        // BinaryMinimalRelativeError(d1,d2) = (sd_re(d1,d2) > thresholdRelative) ?
        // (|d1-d2| < thresholdAbsolute ? 0 : 1) : 0 (libnd4j/include/ops/ops.h class
        // BinaryMinimumAbsoluteRelativeError::op_logic; legacy pairwise transform op 26) -- a
        // boolean combination of two threshold comparisons, piecewise-constant everywhere, so the
        // gradient is 0 a.e.
        return Arrays.asList(sameDiff.zerosLike(larg()), sameDiff.zerosLike(rarg()));
    }
}
