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

package org.nd4j.linalg.api.ops.random.impl;

import lombok.NoArgsConstructor;
import lombok.NonNull;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.linalg.api.buffer.DataBuffer;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.OpContext;
import org.nd4j.linalg.api.ops.random.BaseRandomOp;

import java.util.Arrays;
import java.util.Collections;
import java.util.List;
import java.util.Map;

@NoArgsConstructor
public class DropOut extends BaseRandomOp {

    private double p;

    public DropOut(SameDiff sameDiff, SDVariable input, double p) {
        super(sameDiff, input);
        this.p = p;
        this.extraArgs = new Object[] {p};

    }

    public DropOut(@NonNull INDArray x, double p) {
        this(x, x, p);
    }

    public DropOut(@NonNull INDArray x, @NonNull INDArray z, double p) {
        super(x,null,z);
        this.p = p;
        this.extraArgs = new Object[] {p};
    }

    @Override
    public int opNum() {
        return 1;
    }

    @Override
    public String opName() {
        return "dropout";
    }



    @Override
    public Type opType() {
        return Type.RANDOM;
    }

    @Override
    public void configureWithSameDiff(SameDiff sameDiff) {
        super.configureWithSameDiff(sameDiff);
    }

    @Override
    public void setPropertiesForFunction(Map<String,Object> properties) {
        //for serialization we may get confused with CustomDropout. So we need to check for both
        if(properties.containsKey("probValue")) {
            this.p = (double) properties.get("probValue");
            this.extraArgs = new Object[]{p};
        } else if(properties.containsKey("p")) {
            this.p = (double) properties.get("p");
            this.extraArgs = new Object[]{p};
        }
    }

    @Override
    public Map<String, Object> propertiesForFunction() {
        return Collections.singletonMap("p", p);
    }

    @Override
    public List<DataBuffer> calculateOutputShape(OpContext oc) {
        INDArray input = oc.getInputArray(0);
        return Arrays.asList(input.shapeInfoDataBuffer());
    }

    /**
     * random_ops.h {@code DropOut::op}: {@code out = (randVal>=p) ? 0 : x} -- kept elements pass through
     * unscaled (DropOutInverted is the variant with compensating 1/p scaling). The mask itself isn't
     * exposed as an output, but it is a.e.-recoverable from the output: {@code out != 0} iff the element
     * was kept, ambiguous only on the measure-zero set {@code x == 0} (same a.e. convention as
     * Floor/Round/Ceil's piecewise-constant gradient).
     */
    @Override
    public List<SDVariable> doDiff(List<SDVariable> f1) {
        SDVariable out = outputVariable();
        SDVariable kept = out.neq(0.0).castTo(out.dataType());
        SDVariable dx = f1.get(0).mul(kept);
        return Collections.singletonList(dx);
    }
}
