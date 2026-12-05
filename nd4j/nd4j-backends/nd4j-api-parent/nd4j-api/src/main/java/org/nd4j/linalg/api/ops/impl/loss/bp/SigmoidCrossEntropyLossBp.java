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
import org.nd4j.autodiff.loss.LossReduce;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;

import java.util.List;


@NoArgsConstructor
public class SigmoidCrossEntropyLossBp extends BaseLossBp {
    private double labelSmoothing = 0.0;

    public SigmoidCrossEntropyLossBp(SameDiff sameDiff, LossReduce lossReduce, SDVariable logits, SDVariable weights,
                                     SDVariable labels, double labelSmoothing) {
        super(sameDiff, lossReduce, logits, weights, labels);
        this.labelSmoothing = labelSmoothing;
        tArguments.add(labelSmoothing);
    }


    @Override
    public String opName() {
        return "sigm_cross_entropy_loss_grad";
    }

    @Override
    public List<SDVariable> doDiff(List<SDVariable> grad){
        SDVariable predictions = arg(0);
        SDVariable weights = arg(1);
        SDVariable labels = arg(2);

        SDVariable y = labels.mul(1.0 - labelSmoothing).add(0.5 * labelSmoothing);
        SDVariable sigmoid = sameDiff.nn().sigmoid(predictions);
        SDVariable ep = sigmoid.sub(y);
        SDVariable el = predictions.mul(-(1.0 - labelSmoothing));
        SDVariable epp = sigmoid.mul(sigmoid.rsub(1.0));
        SDVariable epl = sameDiff.onesLike(predictions).mul(-(1.0 - labelSmoothing));
        SDVariable zero = sameDiff.zerosLike(predictions);
        // E = max(x,0) - x*y + log1p(exp(-|x|)), native sigmCrossEntropy.cpp:82-110
        SDVariable absX = sameDiff.math().abs(predictions);
        SDVariable e = absX.add(predictions).mul(0.5).sub(predictions.mul(y))
                .add(sameDiff.math().log1p(sameDiff.math().exp(absX.neg())));

        return secondOrderElementwiseLoss(predictions, weights, labels, grad, e, ep, el, epp, epl, zero);
    }
}
