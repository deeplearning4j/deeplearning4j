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

package org.nd4j.linalg.api.ops.impl.scalar;

import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.imports.NoOpNameFoundException;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.BaseScalarOp;

import java.util.Collections;
import java.util.List;

public class ScalarRemainder extends BaseScalarOp {
    public ScalarRemainder() {}

    public ScalarRemainder(INDArray x, INDArray y, INDArray z, Number num) {
        super(x, y, z, num);
    }

    public ScalarRemainder(INDArray x, Number num) {
        super(x, num);
    }


    public ScalarRemainder(SameDiff sameDiff, SDVariable i_v, Number scalar) {
        super(sameDiff, i_v, scalar);
    }

    public ScalarRemainder(SameDiff sameDiff, SDVariable i_v, Number scalar, boolean inPlace) {
        super(sameDiff, i_v, scalar, inPlace);
    }

    @Override
    public int opNum() {
        return 17;
    }

    @Override
    public String opName() {
        return "remainder_scalar";
    }


    @Override
    public String onnxName() {
        throw new NoOpNameFoundException("No onnx op opName found for " +  opName());
    }

    @Override
    public String tensorflowName() {
        throw new NoOpNameFoundException("No tensorflow op opName found for " +  opName());
    }

    @Override
    public List<SDVariable> doDiff(List<SDVariable> i_v1) {
        // remainder_scalar(x,c) = sd_remainder(x,c) = x - round(x/c)*c (IEEE-style remainder;
        // libnd4j/include/math/templatemath.h sd_remainder -> p_remainder). round(x/c) is
        // piecewise-constant in x, so d/dx = 1 - round'(x/c)*c = 1 a.e. -- the same "treat the
        // piecewise-constant rounding component as frozen at its own kink" convention the accepted
        // mod/floordiv backward family uses. c is a fixed Java scalar (Number), not a graph input,
        // so there is nothing to return a gradient for on that side.
        return Collections.singletonList(i_v1.get(0));
    }
}
