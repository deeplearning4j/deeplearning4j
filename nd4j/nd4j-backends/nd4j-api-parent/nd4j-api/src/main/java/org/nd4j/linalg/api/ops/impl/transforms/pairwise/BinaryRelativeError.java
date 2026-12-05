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

public class BinaryRelativeError extends BaseTransformSameOp {
    private double threshold = 0.0;

    {
        // The native op reads params[0] as the threshold, so every constructor
        // (including the SameDiff ones) must supply it.
        this.extraArgs = new Object[] {threshold};
    }

    public BinaryRelativeError(SameDiff sameDiff, SDVariable i_v1, SDVariable i_v2) {
        super(sameDiff, i_v1, i_v2);
    }

    public BinaryRelativeError(SameDiff sameDiff, SDVariable i_v1, SDVariable i_v2, boolean inPlace) {
        super(sameDiff, i_v1, i_v2, inPlace);
    }

    /**
     * SameDiff counterpart of {@link #BinaryRelativeError(INDArray, INDArray, double)}: the output is 1 where
     * {@code sd_re(x, y) > threshold} and 0 elsewhere (libnd4j/include/ops/ops.h {@code BinaryRelativeError},
     * {@code params[0]} is the threshold). {@code sd_re} lies in [0, 1], so a meaningful threshold is in that range.
     */
    public BinaryRelativeError(SameDiff sameDiff, SDVariable i_v1, SDVariable i_v2, double threshold) {
        super(sameDiff, i_v1, i_v2);
        this.threshold = threshold;
        this.extraArgs = new Object[] {threshold};
    }

    public BinaryRelativeError(SameDiff sameDiff) {
        super(sameDiff);
    }

    public BinaryRelativeError(SameDiff sameDiff, SDVariable i_v, boolean inPlace) {
        super(sameDiff, i_v, inPlace);
    }

    public BinaryRelativeError() {
    }

    public BinaryRelativeError(INDArray x, INDArray y, double threshold) {
        super(x, y, x);
        this.threshold = threshold;
        this.extraArgs = new Object[] {threshold};
    }

    public BinaryRelativeError(INDArray x, INDArray y, INDArray z, double threshold) {
        super(x, y, z);
        this.threshold = threshold;
        this.extraArgs = new Object[] {threshold};
    }

    @Override
    public int opNum() {
        return 25;
    }

    @Override
    public String opName() {
        return "BinaryRelativeError";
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
        // BinaryRelativeError(d1,d2) = sd_re(d1,d2) > threshold ? 1 : 0 (libnd4j/include/ops/ops.h
        // class BinaryRelativeError::op_logic; legacy pairwise transform op 25) -- a boolean
        // comparison, piecewise-constant everywhere, so the gradient is 0 a.e.
        return Arrays.asList(sameDiff.zerosLike(larg()), sameDiff.zerosLike(rarg()));
    }
}
