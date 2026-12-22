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

package org.nd4j.linalg.api.ops.impl.transforms.pairwise.arithmetic;

import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.imports.NoOpNameFoundException;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.BaseTransformAnyOp;
import org.nd4j.linalg.api.ops.impl.transforms.pairwise.arithmetic.bp.AddBpOp;
import org.nd4j.linalg.api.ops.impl.transforms.strict.Rint;

import java.util.Arrays;
import java.util.List;

public class RemainderOp extends BaseTransformAnyOp {
    public RemainderOp(SameDiff sameDiff, SDVariable i_v1, SDVariable i_v2) {
        super(sameDiff, i_v1, i_v2);
    }

    public RemainderOp(SameDiff sameDiff, SDVariable i_v1, SDVariable i_v2, boolean inPlace) {
        super(sameDiff, i_v1, i_v2, inPlace);
    }

    public RemainderOp(SameDiff sameDiff) {
        super(sameDiff);
    }

    public RemainderOp(SameDiff sameDiff, SDVariable i_v, boolean inPlace) {
        super(sameDiff, i_v, inPlace);
    }

    public RemainderOp() {}

    public RemainderOp(INDArray x) {
        super(x);
    }

    public RemainderOp(INDArray x, INDArray z) {
        super(x, z);
    }

    public RemainderOp(INDArray x, INDArray y, INDArray z) {
        super(x, y, z);
    }

    @Override
    public int opNum() {
        return 14;
    }

    @Override
    public String opName() {
        return "remainder";
    }

    @Override
    public String onnxName() {
        throw new NoOpNameFoundException("No onnx op opName found for " +  opName());
    }

    @Override
    public String tensorflowName() {
        throw new NoOpNameFoundException("No tensorflow op opName found for " +  opName());
    }

    /**
     * Native pairwise op 14 ({@code ops.h Remainder -> sd_remainder -> C remainder()}) is the IEEE
     * remainder r = x - n*y with n = x/y rounded half to even, not a truncated or floored mod.
     * Away from the jumps of n, dr/dx = 1 and dr/dy = -n. n is recovered from the forward
     * result as rint((x - r)/y), the quotient remainder() actually used. AddBpOp reduces each
     * term to its operand's shape.
     */
    @Override
    public List<SDVariable> doDiff(List<SDVariable> f1) {
        SDVariable x = larg();
        SDVariable y = rarg();
        SDVariable g = f1.get(0);
        SDVariable n = new Rint(sameDiff, x.sub(outputVariable()).div(y), false).outputVariable();
        SDVariable dx = new AddBpOp(sameDiff, x, y, g).outputVariables()[0];
        SDVariable dy = new AddBpOp(sameDiff, x, y, g.mul(n).neg()).outputVariables()[1];
        return Arrays.asList(dx, dy);
    }
}
