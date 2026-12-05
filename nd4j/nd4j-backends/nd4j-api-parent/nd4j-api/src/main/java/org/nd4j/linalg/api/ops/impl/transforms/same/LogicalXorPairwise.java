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

package org.nd4j.linalg.api.ops.impl.transforms.same;

import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.imports.NoOpNameFoundException;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.BaseTransformSameOp;

import java.util.Arrays;
import java.util.List;

/**
 * The legacy pairwise LogicalXor kernel (native PAIRWISE_TRANSFORM_OPS 28, libnd4j/include/loops/legacy_ops.h):
 * {@code z = bitwiseOperand(x) ^ bitwiseOperand(y)} in x's type (ops.h LogicalXor). An integral operand is used as
 * is; a floating one through ops.h saturatedInt. Not the declarable {@code boolean_xor} op, which is BOOL-only.
 */
public class LogicalXorPairwise extends BaseTransformSameOp {

    public LogicalXorPairwise(SameDiff sameDiff, SDVariable x, SDVariable y) {
        super(sameDiff, x, y);
    }

    public LogicalXorPairwise() {}

    public LogicalXorPairwise(INDArray x, INDArray y, INDArray z) {
        super(x, y, z);
    }

    @Override
    public int opNum() {
        return 28;
    }

    @Override
    public String opName() {
        return "logicalxor_pairwise";
    }

    @Override
    public List<SDVariable> doDiff(List<SDVariable> f1) {
        return Arrays.asList(sameDiff.zerosLike(larg()), sameDiff.zerosLike(rarg()));
    }

    @Override
    public String onnxName() {
        throw new NoOpNameFoundException("No onnx op opName found for " + opName());
    }

    @Override
    public String tensorflowName() {
        throw new NoOpNameFoundException("No tensorflow op opName found for " + opName());
    }
}
