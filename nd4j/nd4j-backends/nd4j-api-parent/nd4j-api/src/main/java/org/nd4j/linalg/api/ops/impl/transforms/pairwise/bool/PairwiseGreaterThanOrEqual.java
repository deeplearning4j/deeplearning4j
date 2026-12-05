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

package org.nd4j.linalg.api.ops.impl.transforms.pairwise.bool;

import lombok.NonNull;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.imports.NoOpNameFoundException;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.BaseTransformBoolOp;

import java.util.Arrays;
import java.util.List;

/**
 * 2-operand PAIRWISE_BOOL GreaterThanOrEqual (opNum 4): {@code d1 >= d2}. Named {@code
 * PairwiseGreaterThanOrEqual} rather than {@code GreaterThanOrEqual} to avoid colliding with the
 * unrelated CUSTOM-op {@code org.nd4j.linalg.api.ops.impl.transforms.custom.GreaterThanOrEqual}
 * already relied on (via its star import) by {@code LegacyOpMapper.broadcastOpClass}.
 */
public class PairwiseGreaterThanOrEqual extends BaseTransformBoolOp {

    protected double comparable = 0.0;

    public PairwiseGreaterThanOrEqual(SameDiff sameDiff, SDVariable ix, SDVariable iy) {
        super(sameDiff, ix, iy);
    }

    public PairwiseGreaterThanOrEqual(SameDiff sameDiff, SDVariable i_v, boolean inPlace) {
        super(sameDiff, i_v, inPlace);
        this.extraArgs = new Object[] {this.comparable};
    }

    public PairwiseGreaterThanOrEqual(SameDiff sameDiff, SDVariable i_v, boolean inPlace, double comparable) {
        super(sameDiff, i_v, inPlace);
        this.comparable = comparable;
        this.extraArgs = new Object[] {this.comparable};
    }

    public PairwiseGreaterThanOrEqual() {}

    public PairwiseGreaterThanOrEqual(@NonNull INDArray x, @NonNull INDArray y) {
        this(x, y, 0.0);
    }

    public PairwiseGreaterThanOrEqual(@NonNull INDArray x, @NonNull INDArray y, Number comparable) {
        this(x, y, x, comparable);
    }

    public PairwiseGreaterThanOrEqual(@NonNull INDArray x, @NonNull INDArray y, INDArray z) {
        this(x, y, z, 0.0);
    }

    public PairwiseGreaterThanOrEqual(@NonNull INDArray x, @NonNull INDArray y, INDArray z, Number comparable) {
        super(x, y, z);
        this.comparable = comparable.doubleValue();
        this.extraArgs = new Object[] {this.comparable};
    }

    @Override
    public int opNum() {
        return 4;
    }

    @Override
    public Type getOpType() {
        return Type.PAIRWISE_BOOL;
    }

    @Override
    public Type opType() {
        return Type.PAIRWISE_BOOL;
    }

    @Override
    public String opName() {
        return "pairwise_bool_greaterthanorequal";
    }

    @Override
    public String onnxName() {
        throw new NoOpNameFoundException("No onnx op opName found for " +  opName());
    }

    @Override
    public String tensorflowName() {
        throw new NoOpNameFoundException("No Tensorflow op opName found for " +  opName());
    }

    @Override
    public List<SDVariable> doDiff(List<SDVariable> f1) {
        return Arrays.asList(sameDiff.zerosLike(larg()), sameDiff.zerosLike(rarg()));
    }
}
