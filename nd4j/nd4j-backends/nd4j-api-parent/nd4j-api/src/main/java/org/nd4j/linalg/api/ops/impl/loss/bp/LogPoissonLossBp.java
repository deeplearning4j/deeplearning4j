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
public class LogPoissonLossBp extends BaseLossBp {

    private boolean full = false;

    public LogPoissonLossBp(SameDiff sameDiff, LossReduce lossReduce, SDVariable predictions, SDVariable weights, SDVariable labels){
        this(sameDiff, lossReduce, predictions, weights, labels, false);
    }
    
    public LogPoissonLossBp(SameDiff sameDiff, LossReduce lossReduce, SDVariable predictions, SDVariable weights, SDVariable labels, boolean full){
        super(sameDiff, lossReduce, predictions, weights, labels);
        this.full = full;
        addArgs();
    }

    @Override
    protected void addArgs(){
       super.addArgs();
        if(full){
            iArguments.add((long) 1);
        }
    }

    @Override
    public String opName() {
        return "log_poisson_loss_grad";
    }

    @Override
    public List<SDVariable> doDiff(List<SDVariable> grad){
        SDVariable predictions = arg(0);
        SDVariable weights = arg(1);
        SDVariable labels = arg(2);

        SDVariable expP = sameDiff.math().exp(predictions);
        SDVariable ep = expP.sub(labels);
        SDVariable el = predictions.neg();
        SDVariable epl = sameDiff.onesLike(predictions).neg();
        SDVariable ell = sameDiff.zerosLike(predictions);
        // E = exp(c) - z*c (ops.h LogPoissonLoss), plus, in the full case, the Stirling term
        // z*log(z) - z + 0.5*log(2*pi*z) for z > 1 and 0 for z <= 1 (ops.h LogPoissonLossFull).
        SDVariable e = expP.sub(labels.mul(predictions));
        if (full) {
            // Native's full-case first order El is step(z-1)*(log(z) + 0.5/z) - c
            // (log_poisson_loss.cpp): the Stirling term contributes log(z) + 0.5/z - 1 for z > 1,
            // and the -1 cancels the plain loss's own -z derivative exactly. Ell is its
            // z-derivative step(z-1)*(1/z - 0.5/z^2); Ep/Epp/Epl are untouched (the Stirling term
            // has no P-dependence). Every Stirling factor is evaluated at zc = max(z, 1) and then
            // masked, so the masked-out z <= 1 lanes (z = 0 targets included) stay finite.
            SDVariable stirlingMask = labels.gt(1.0).castTo(labels.dataType());
            SDVariable zc = sameDiff.math().max(labels, sameDiff.onesLike(labels));
            el = predictions.neg().add(stirlingMask.mul(sameDiff.math().log(zc).add(zc.rdiv(0.5))));
            ell = stirlingMask.mul(zc.rdiv(1.0).sub(zc.mul(zc).rdiv(0.5)));
            SDVariable stirling = zc.mul(sameDiff.math().log(zc)).sub(zc)
                    .add(sameDiff.math().log(zc.mul(2.0 * Math.PI)).mul(0.5));
            e = e.add(stirlingMask.mul(stirling));
        }

        return secondOrderElementwiseLoss(predictions, weights, labels, grad, e, ep, el, expP, epl, ell);
    }

}
