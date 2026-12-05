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

package org.nd4j.linalg.api.ops.impl.indexaccum;

import lombok.Data;
import lombok.NoArgsConstructor;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.imports.NoOpNameFoundException;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.BaseIndexAccumulation;

import java.util.Collections;
import java.util.List;

/**
 * INDEX_REDUCE IndexAbsoluteMax (opNum 2): the index of the maximum absolute value along the
 * reduction dimensions. Unlike {@link FirstIndex}/{@link LastIndex}, this is not a condition
 * search -- it has no {@code Condition} parameter.
 */
@Data
@NoArgsConstructor
public class IndexAbsoluteMax extends BaseIndexAccumulation {

    public IndexAbsoluteMax(SameDiff sameDiff, SDVariable i_v, boolean keepDims, long... dimensions) {
        super(sameDiff, i_v, keepDims, dimensions);
    }

    public IndexAbsoluteMax(SameDiff sameDiff, SDVariable i_v, long... dimensions) {
        this(sameDiff, i_v, false, dimensions);
    }

    public IndexAbsoluteMax(INDArray x, long... dimension) {
        super(x, dimension);
    }

    public IndexAbsoluteMax(INDArray x, boolean keepDims, long... dimension) {
        super(x, keepDims, dimension);
    }

    public IndexAbsoluteMax(INDArray x, INDArray z, long... dimension) {
        super(x, z, dimension);
    }

    @Override
    public int opNum() {
        return 2;
    }

    @Override
    public String opName() {
        return "index_absolute_max";
    }

    @Override
    public List<SDVariable> doDiff(List<SDVariable> f1) {
        return Collections.singletonList(sameDiff.zerosLike(arg()));
    }

    @Override
    public String onnxName() {
        throw new NoOpNameFoundException("No onnx op opName found for " +  opName());
    }

    @Override
    public String tensorflowName() {
        throw new NoOpNameFoundException("No tensorflow op opName found for " +  opName());
    }

}
