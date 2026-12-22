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

package org.nd4j.linalg.api.ops.impl.transforms.custom;

import java.util.Collections;
import java.util.List;
import lombok.NonNull;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.common.base.Preconditions;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.api.ops.impl.transforms.gradient.LeakyReLUBp;

/**
 * The {@code lrelu} declarable (generic/nn/activations/lrelu.cpp): {@code applyScalar(scalar::LeakyRELU, alpha)},
 * {@code x < 0 ? alpha * x : x}, with alpha its tArg 0 (default 0.01 when the call carries none). The legacy scalar
 * op {@code LeakyReLU} (SCALAR_OPS 35, scalar/LeakyRELU) runs the same functor through a different
 * slot; this is the declarable a graph reaches by the op name {@code lrelu}.
 */
public class LRelu extends DynamicCustomOp {
    public static final double DEFAULT_ALPHA = 0.01;
    private double alpha = DEFAULT_ALPHA;

    public LRelu() { }

    /** No alpha: the call carries no tArg, and lrelu applies its own default 0.01 (lrelu.cpp:34). */
    public LRelu(SameDiff sd, SDVariable x) {
        super(sd, new SDVariable[]{x});
    }

    public LRelu(SameDiff sd, SDVariable x, double alpha) {
        super(sd, new SDVariable[]{x});
        this.alpha = alpha;
        addTArgument(alpha);
    }

    public LRelu(@NonNull INDArray x, INDArray output, double alpha) {
        super(new INDArray[]{x}, wrapOrNull(output));
        this.alpha = alpha;
        addTArgument(alpha);
    }

    public LRelu(@NonNull INDArray x, double alpha) {
        this(x, null, alpha);
    }

    @Override
    public String opName() {
        return "lrelu";
    }

    /** A CONFIGURABLE_OP's output is its input's type and shape (lrelu.cpp; DECLARE_TYPES admits ALL_FLOATS out). */
    @Override
    public List<DataType> calculateOutputDataTypes(List<DataType> dataTypes) {
        Preconditions.checkArgument(dataTypes != null && dataTypes.size() == 1,
                "Expected exactly 1 input datatype, got %s", dataTypes);
        return Collections.singletonList(dataTypes.get(0));
    }

    /** {@code dL/dx = dL/dz * (x >= 0 ? 1 : alpha)}: the lrelu_bp declarable over x and the incoming gradient. */
    @Override
    public List<SDVariable> doDiff(List<SDVariable> f1) {
        return Collections.singletonList(new LeakyReLUBp(sameDiff, arg(0), f1.get(0), alpha).outputVariable());
    }
}
