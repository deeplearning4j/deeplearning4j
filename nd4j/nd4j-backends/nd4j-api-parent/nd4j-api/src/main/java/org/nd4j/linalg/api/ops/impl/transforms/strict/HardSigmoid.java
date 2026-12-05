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

package org.nd4j.linalg.api.ops.impl.transforms.strict;

import lombok.NoArgsConstructor;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.BaseTransformStrictOp;
import org.nd4j.linalg.api.ops.impl.transforms.gradient.HardSigmoidBp;

import java.util.List;

/**
 * Hard sigmoid: a piecewise-linear approximation of the logistic sigmoid, matching native
 * legacy TRANSFORM_STRICT op 36 (ops.h HardSigmoid) and the declarable {@code hardsigmoid}
 * CONFIGURABLE_OP_IMPL (libnd4j/include/ops/declarable/generic/nn/activations/hardsigmoid.cpp),
 * same dual legacy-opNum/declarable-name pattern as the sibling {@link HardTanh}/{@link SoftSign}
 * /{@link SELU}/{@link RationalTanh}/{@link RectifiedTanh} classes in this package.
 */
@NoArgsConstructor
public class HardSigmoid extends BaseTransformStrictOp {
    public HardSigmoid(SameDiff sameDiff, SDVariable i_v, boolean inPlace) {
        super(sameDiff, i_v, inPlace);
    }

    public HardSigmoid(SameDiff sameDiff, SDVariable i_v) {
        this(sameDiff, i_v, false);
    }

    public HardSigmoid(INDArray x, INDArray z) {
        super(x, z);
    }

    public HardSigmoid(INDArray x) {
        super(x);
    }

    @Override
    public int opNum() {
        return 36;
    }

    @Override
    public String opName() {
        return "hardsigmoid";
    }

    @Override
    public String onnxName() {
        return "HardSigmoid";
    }

    @Override
    public String tensorflowName() {
        return "HardSigmoid";
    }

    @Override
    public List<SDVariable> doDiff(List<SDVariable> i_v) {
        return new HardSigmoidBp(sameDiff, arg(), i_v.get(0)).outputs();
    }
}
