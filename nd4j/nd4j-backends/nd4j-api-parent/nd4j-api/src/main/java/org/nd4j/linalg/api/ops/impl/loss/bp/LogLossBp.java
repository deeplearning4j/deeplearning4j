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

import java.util.List;

public class LogLossBp extends BaseLossBp {

    private double epsilon;

    public LogLossBp(SameDiff sameDiff, LossReduce lossReduce, SDVariable predictions, SDVariable weights, SDVariable labels, double epsilon){
        super(sameDiff, lossReduce, predictions, weights, labels);
        this.epsilon = epsilon;
        addTArgument(epsilon);
    }

    public LogLossBp(){ }

    @Override
    public String opName() {
        return "log_loss_grad";
    }

    @Override
    public List<SDVariable> doDiff(List<SDVariable> grad){
        SDVariable predictions = arg(0);
        SDVariable weights = arg(1);
        SDVariable labels = arg(2);

        SDVariable pPlusEps = predictions.add(epsilon);
        SDVariable onePlusEpsMinusP = predictions.rsub(1.0 + epsilon);
        SDVariable oneMinusLabels = labels.rsub(1.0);

        SDVariable ep = oneMinusLabels.div(onePlusEpsMinusP).sub(labels.div(pPlusEps));
        SDVariable el = sameDiff.math().log(pPlusEps.rdiv(1.0 + 2.0 * epsilon).sub(1.0));
        SDVariable epp = labels.div(pPlusEps.mul(pPlusEps))
                .add(oneMinusLabels.div(onePlusEpsMinusP.mul(onePlusEpsMinusP)));
        SDVariable epl = pPlusEps.rdiv(1.0).add(onePlusEpsMinusP.rdiv(1.0)).neg();
        SDVariable zero = sameDiff.zerosLike(predictions);
        // E = -labels*log(p+eps) - (1-labels)*log(1+eps-p), native logLoss.cpp:79-110
        SDVariable e = labels.mul(sameDiff.math().log(pPlusEps)).neg()
                .sub(oneMinusLabels.mul(sameDiff.math().log1p(predictions.rsub(epsilon))));

        return secondOrderElementwiseLoss(predictions, weights, labels, grad, e, ep, el, epp, epl, zero);
    }

}
