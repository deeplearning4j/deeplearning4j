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
package org.nd4j.linalg.api.ops.impl.layers.convolution;


import lombok.Getter;
import lombok.NoArgsConstructor;
import lombok.extern.slf4j.Slf4j;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.common.base.Preconditions;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;

import java.util.Arrays;
import java.util.Collections;
import java.util.List;
import java.util.Map;

/**
 * Upsampling3d operation
 */
@Slf4j
@Getter
@NoArgsConstructor
public class Upsampling3d extends DynamicCustomOp {


    protected boolean ncdhw;
    protected int scaleH;
    protected int scaleW;
    protected int scaleD;

    public Upsampling3d(SameDiff sameDiff, SDVariable input, boolean ncdhw, int scaleD, int scaleH, int scaleW) {
        super("upsampling3d",sameDiff, new SDVariable[]{input});
        this.ncdhw = ncdhw;

        this.scaleD = scaleD;
        this.scaleH = scaleH;
        this.scaleW = scaleW;

        addIArgument(scaleD, scaleH, scaleW, ncdhw ? 1 : 0);
    }

    /**
     * The native op reads INT_ARG(0..2) as the depth/height/width factors and INT_ARG(3) as isNCDHW
     * (1 = NCDHW, 0 = NDHWC), the layout the DL4J Upsampling3D layer passes. The parameter order matches
     * {@code NDCNN.upsampling3d(input, ncdhw, scaleD, scaleH, scaleW)}.
     */
    public Upsampling3d(INDArray input, boolean ncdhw, int scaleD, int scaleH, int scaleW) {
        super(new INDArray[]{input}, null);
        this.ncdhw = ncdhw;

        this.scaleD = scaleD;
        this.scaleH = scaleH;
        this.scaleW = scaleW;

        addIArgument(scaleD, scaleH, scaleW, ncdhw ? 1 : 0);
    }



    @Override
    public String opName() {
        return "upsampling3d";
    }


    @Override
    public void configureFromArguments() {
        super.configureFromArguments();
        if(iArguments.size() >= 3) {
            this.scaleD = iArguments.get(0).intValue();
            this.scaleH = iArguments.get(1).intValue();
            this.scaleW = iArguments.get(2).intValue();
        }
        //the native op defaults a missing INT_ARG(3) to 0 (NDHWC)
        this.ncdhw = iArguments.size() > 3 && iArguments.get(3) != 0;
    }

    @Override
    public void setPropertiesForFunction(Map<String, Object> properties) {
        super.setPropertiesForFunction(properties);
    }

    @Override
    public List<SDVariable> doDiff(List<SDVariable> f1) {
        return Arrays.asList(new Upsampling3dBp(sameDiff, arg(0), f1.get(0), this.ncdhw,
                this.scaleD, this.scaleH, this.scaleW).outputVariables());
    }

    @Override
    public List<DataType> calculateOutputDataTypes(List<DataType> inputDataTypes){
        Preconditions.checkState(inputDataTypes != null && inputDataTypes.size() == 1, "Expected 1 input data type for %s, got %s", getClass(), inputDataTypes);
        return Collections.singletonList(inputDataTypes.get(0));
    }
}
