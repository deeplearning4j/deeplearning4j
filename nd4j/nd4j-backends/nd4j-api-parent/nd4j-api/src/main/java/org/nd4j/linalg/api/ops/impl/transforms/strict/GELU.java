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
import org.nd4j.common.base.Preconditions;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.BaseTransformStrictOp;

import java.util.Collections;
import java.util.List;

/**
 * GELU as native transform 53: x * sigmoid(1.702 * x). The tanh form is {@link PreciseGELU} (transform 55).
 */
@NoArgsConstructor
public class GELU extends BaseTransformStrictOp {
    public GELU(SameDiff sameDiff, SDVariable i_v, boolean inPlace, boolean precise) {
        super(sameDiff, i_v, inPlace);
        Preconditions.checkArgument(!precise,
                "GELU is the sigmoid approximation; use PreciseGELU for the tanh form");
    }

    public GELU(SameDiff sameDiff, SDVariable i_v, boolean precise) {
        this(sameDiff, i_v, false, precise);
    }

    public GELU(SameDiff sameDiff, SDVariable i_v) {
        this(sameDiff, i_v, false, false);
    }

    public GELU(INDArray x, INDArray z) {
        super(x, z);
    }

    public GELU(INDArray ndArray) {
        super(ndArray);
    }

    @Override
    public int opNum() {
        return 53;
    }

    @Override
    public String opName() {
        return "gelu";
    }

    @Override
    public List<SDVariable> doDiff(List<SDVariable> i_v) {
        SDVariable ret = new GELUDerivative(sameDiff, arg(), false).outputVariable().mul(i_v.get(0));
        return Collections.singletonList(ret);
    }


}
