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

import org.nd4j.autodiff.loss.LossReduce;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.common.base.Preconditions;

import java.util.List;

public class HuberLossBp extends BaseLossBp {
    private double delta;

    public HuberLossBp(SameDiff sameDiff, LossReduce lossReduce, SDVariable predictions, SDVariable weights, SDVariable labels, double delta){
        super(sameDiff, lossReduce, predictions, weights, labels);
        Preconditions.checkState(delta >= 0.0, "Delta must be >= 0.0. Got: %s", delta);
        this.delta = delta;
        tArguments.add(delta);
    }

    public HuberLossBp(){ }

    @Override
    public String opName() {
        return "huber_loss_grad";
    }

    @Override
    public List<SDVariable> doDiff(List<SDVariable> grad){
        SDVariable predictions = arg(0);
        SDVariable weights = arg(1);
        SDVariable labels = arg(2);

        SDVariable diff = predictions.sub(labels);
        SDVariable ep = sameDiff.math().clipByValue(diff, -delta, delta);
        SDVariable el = ep.neg();
        SDVariable indicator = sameDiff.math().abs(diff).lt(delta).castTo(predictions.dataType());
        SDVariable epl = indicator.neg();
        // E = 0.5*min(|diff|,delta)^2 + delta*(|diff| - min(|diff|,delta)), native huberLoss.cpp:85-104
        // quadratic = min(|diff|, delta): clipByValue on the non-negative |diff| (delta >= 0
        // is constructor-checked) clips only its upper end, which IS min(|diff|, delta).
        SDVariable absDiff = sameDiff.math().abs(diff);
        SDVariable quadratic = sameDiff.math().clipByValue(absDiff, 0.0, delta);
        SDVariable linear = absDiff.sub(quadratic).mul(delta);
        SDVariable e = quadratic.mul(quadratic).mul(0.5).add(linear);

        return secondOrderElementwiseLoss(predictions, weights, labels, grad, e, ep, el, indicator, epl, indicator);
    }

}
