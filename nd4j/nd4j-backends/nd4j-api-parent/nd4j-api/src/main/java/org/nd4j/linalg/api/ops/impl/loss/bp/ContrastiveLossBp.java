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

package org.nd4j.linalg.api.ops.impl.loss.bp;

import lombok.NoArgsConstructor;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ops.DynamicCustomOp;

import java.util.Arrays;
import java.util.List;

/**
 * Backward pass for InfoNCE Contrastive Loss.
 *
 * Inputs:
 *   0: imageEmbeddings [batch, embedDim]
 *   1: textEmbeddings  [batch, embedDim]
 *
 * Float args:
 *   0: temperature
 *
 * Outputs:
 *   0: dL/dImageEmbeddings [batch, embedDim]
 *   1: dL/dTextEmbeddings  [batch, embedDim]
 *
 * Adam Gibson
 */
@NoArgsConstructor
public class ContrastiveLossBp extends DynamicCustomOp {

    private double temperature = 1.0;

    public ContrastiveLossBp(SameDiff sameDiff, SDVariable imageEmbeddings,
                              SDVariable textEmbeddings, double temperature) {
        super(null, sameDiff, new SDVariable[]{imageEmbeddings, textEmbeddings}, false);
        this.temperature = temperature;
        addTArgument(temperature);
    }

    @Override
    public String opName() {
        return "contrastive_loss_grad";
    }

    @Override
    public List<SDVariable> doDiff(List<SDVariable> grad) {
        SDVariable image = arg(0);
        SDVariable text = arg(1);
        SDVariable uImage = grad.get(0);
        SDVariable uText = grad.get(1);

        SDVariable batch = sameDiff.sizeAt(image, 0);
        SDVariable scale = sameDiff.constant(1.0).div(batch.castTo(DataType.DOUBLE).mul(2.0));

        SDVariable logits = image.mmul(sameDiff.transpose(text)).mul(temperature);
        SDVariable rowSm = sameDiff.nn().softmax(logits, 1);
        SDVariable colSm = sameDiff.nn().softmax(logits, 0);
        SDVariable eye = sameDiff.math().eye(batch).castTo(logits.dataType());
        SDVariable dLdLogits = rowSm.add(colSm).sub(eye.mul(2.0)).mul(scale.mul(temperature));

        SDVariable h = uImage.mmul(sameDiff.transpose(text)).add(image.mmul(sameDiff.transpose(uText)));

        SDVariable rowJvpH = rowSm.mul(h.sub(h.mul(rowSm).sum(true, 1)));
        SDVariable colJvpH = colSm.mul(h.sub(h.mul(colSm).sum(true, 0)));
        SDVariable jvpSum = rowJvpH.add(colJvpH).mul(scale.mul(temperature * temperature));

        SDVariable outImage = jvpSum.mmul(text).add(dLdLogits.mmul(uText));
        SDVariable outText = sameDiff.transpose(jvpSum).mmul(image).add(sameDiff.transpose(dLdLogits).mmul(uImage));

        return Arrays.asList(outImage, outText);
    }

    @Override
    public List<DataType> calculateOutputDataTypes(List<DataType> inputDataTypes) {
        return Arrays.asList(inputDataTypes.get(0), inputDataTypes.get(1));
    }

    @Override
    public int getNumOutputs() {
        return 2;
    }
}
