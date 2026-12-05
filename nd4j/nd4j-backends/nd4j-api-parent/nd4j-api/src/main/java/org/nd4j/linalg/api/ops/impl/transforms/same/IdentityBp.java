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

import lombok.NoArgsConstructor;
import lombok.NonNull;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;

import java.util.Collections;
import java.util.List;

/**
 * Typed gradient op for the native {@code identity_bp} op
 * (libnd4j/include/ops/declarable/generic/nn/activations/identity.cpp:
 * {@code CUSTOM_OP_IMPL(identity_bp, 2, 1, true, 0, 0)}, {@code z->assign(epsilon)}).
 *
 * <p>Note {@link Identity}'s own {@code doDiff} builds its gradient from
 * {@code sameDiff.identity(...)} rather than this op, so {@code identity_bp} previously had
 * no SameDiff-graph Java entry point at all (confirmed: no caller anywhere in {@code nd4j}
 * outside the op-def resource catalog). This class exists so the op can be exercised directly
 * as a graph node -- e.g. for lane-coverage/parity testing -- without resorting to
 * {@code DynamicCustomOp.builder("identity_bp")}.
 */
@NoArgsConstructor
public class IdentityBp extends DynamicCustomOp {

    public IdentityBp(@NonNull SameDiff sameDiff, @NonNull SDVariable input, @NonNull SDVariable gradO) {
        super("identity_bp", sameDiff, new SDVariable[]{input, gradO});
    }

    public IdentityBp(@NonNull INDArray input, @NonNull INDArray gradO) {
        super(new INDArray[]{input, gradO}, null);
    }

    @Override
    public String opName() {
        return "identity_bp";
    }

    @Override
    public List<DataType> calculateOutputDataTypes(List<DataType> inputDataTypes) {
        return Collections.singletonList(inputDataTypes.get(1));
    }
}
