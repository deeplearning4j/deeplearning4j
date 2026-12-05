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

public class HingeLossBp extends BaseLossBp {


    public HingeLossBp(SameDiff sameDiff, LossReduce lossReduce, SDVariable predictions, SDVariable weights, SDVariable labels){
        super(sameDiff, lossReduce, predictions, weights, labels);
    }

    public HingeLossBp(){ }

    @Override
    public String opName() {
        return "hinge_loss_grad";
    }

    @Override
    public List<SDVariable> doDiff(List<SDVariable> grad){
        SDVariable predictions = arg(0);
        SDVariable weights = arg(1);
        SDVariable labels = arg(2);

        SDVariable z = labels.mul(2.0).sub(1.0);
        SDVariable margin = z.mul(predictions);
        SDVariable mask = sameDiff.math().sign(sameDiff.nn().relu(margin.rsub(1.0), 0.0));

        SDVariable ep = z.neg().mul(mask);
        SDVariable el = predictions.mul(-2.0).mul(mask);
        SDVariable epl = mask.mul(-2.0);
        SDVariable zero = sameDiff.zerosLike(predictions);
        SDVariable e = sameDiff.nn().relu(margin.rsub(1.0), 0.0);

        return secondOrderElementwiseLoss(predictions, weights, labels, grad, e, ep, el, zero, epl, zero);
    }

}
