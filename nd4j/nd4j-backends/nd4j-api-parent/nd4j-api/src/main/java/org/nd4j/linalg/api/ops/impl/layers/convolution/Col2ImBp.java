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

import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.common.base.Preconditions;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.api.ops.impl.layers.convolution.config.Conv2DConfig;
import org.nd4j.linalg.api.ops.impl.layers.convolution.config.PaddingMode;

import java.util.Arrays;
import java.util.Collections;
import java.util.List;
import java.util.Map;

public class Col2ImBp extends DynamicCustomOp {

    protected Conv2DConfig conv2DConfig;

    public Col2ImBp(SameDiff sameDiff, SDVariable columns, SDVariable gradAtImage, Conv2DConfig conv2DConfig) {
        super(null, sameDiff, new SDVariable[]{columns, gradAtImage});
        this.conv2DConfig = conv2DConfig;
        addArgs();
    }

    public Col2ImBp() {}

    protected void addArgs() {
        addIArgument(conv2DConfig.getSH());
        addIArgument(conv2DConfig.getSW());
        addIArgument(conv2DConfig.getPH());
        addIArgument(conv2DConfig.getPW());
        addIArgument(conv2DConfig.getKH());
        addIArgument(conv2DConfig.getKW());
        addIArgument(conv2DConfig.getDH());
        addIArgument(conv2DConfig.getDW());
        addIArgument(conv2DConfig.getPaddingMode().index);
    }

    @Override
    public void configureFromArguments() {
        super.configureFromArguments();
        if (conv2DConfig == null && iArguments.size() >= 9) {
            this.conv2DConfig = Conv2DConfig.builder()
                    .sH(iArguments.get(0))
                    .sW(iArguments.get(1))
                    .pH(iArguments.get(2))
                    .pW(iArguments.get(3))
                    .kH(iArguments.get(4))
                    .kW(iArguments.get(5))
                    .dH(iArguments.get(6))
                    .dW(iArguments.get(7))
                    .paddingMode(PaddingMode.fromNumber(iArguments.get(8).intValue()))
                    .build();
        }
    }

    @Override
    public Map<String, Object> propertiesForFunction() {
        if (conv2DConfig == null) {
            configureFromArguments();
        }
        return conv2DConfig != null ? conv2DConfig.toProperties() : Collections.emptyMap();
    }

    @Override
    public String opName() {
        return "col2im_bp";
    }

    @Override
    public List<SDVariable> doDiff(List<SDVariable> f1) {
        if (conv2DConfig == null) {
            configureFromArguments();
        }
        // col2im_bp(columns, gradAtImage) = im2col(gradAtImage) with the patch kernel size read from
        // columns' own runtime shape (see ops/declarable/generic/nn/convo/col2im.cpp CUSTOM_OP_IMPL(col2im_bp)).
        // columns (input 0) is read only for its shape, never its values, so it is a dead input, same as
        // im2col_bp's own "input" argument (Im2colBp.doDiff above). col2im_bp is linear in gradAtImage, and
        // its adjoint is col2im itself (the same adjoint relationship Col2Im.doDiff uses in the opposite
        // direction): the upstream gradient u (shaped like columns) maps back to a gradient at gradAtImage
        // via col2im(u), using the same Conv2DConfig this op was built with (its kH/kW already carry
        // col2im's own imgHeight/imgWidth, exactly what Col2Im's constructor expects).
        SDVariable columns = arg(0);
        SDVariable u = f1.get(0);
        SDVariable dGradAtImage = new Col2Im(sameDiff, u, conv2DConfig).outputVariable();
        SDVariable dColumns = sameDiff.zerosLike(columns);
        return Arrays.asList(dColumns, dGradAtImage);
    }

    @Override
    public List<DataType> calculateOutputDataTypes(List<DataType> inputDataTypes) {
        Preconditions.checkState(inputDataTypes != null && inputDataTypes.size() == 2,
                "Expected 2 input data types for %s, got %s", getClass(), inputDataTypes);
        return Collections.singletonList(inputDataTypes.get(0));
    }
}
