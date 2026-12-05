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

public class CosineDistanceLossBp extends BaseLossBp {

    private int dimension;

    public CosineDistanceLossBp(SameDiff sameDiff, LossReduce lossReduce, SDVariable predictions, SDVariable weights, SDVariable labels, int dimension){
        super(sameDiff, lossReduce, predictions, weights, labels);
        this.dimension = dimension;
        this.addIArgument(dimension);
    }

    public CosineDistanceLossBp(){ }

    @Override
    public String opName() {
        return "cosine_distance_loss_grad";
    }

    @Override
    public List<SDVariable> doDiff(List<SDVariable> grad){
        SDVariable predictions = arg(0);
        SDVariable weights = arg(1);
        SDVariable labels = arg(2);
        SDVariable uPred = grad.get(0);
        SDVariable uWeights = grad.get(1);
        SDVariable uLabels = grad.get(2);

        SDVariable erow = predictions.mul(labels).sum(true, dimension).rsub(1.0);
        SDVariable ep = labels.neg();
        SDVariable el = predictions.neg();
        SDVariable zero = sameDiff.zerosLike(predictions);
        SDVariable negOne = sameDiff.onesLike(predictions).neg();

        SDVariable[] modeOne = elementwiseModeOneSecondOrder(predictions, weights, uPred, uWeights, uLabels,
                ep, el, zero, negOne, zero);

        // erow keeps dims (sum(true, dimension)): it stays at predictions' own rank, never
        // reduced to rank 1 regardless of what that rank is, so eRankTiedToPredictionsRank=false.
        return applyLossReduceSecondOrder(lossReduce, predictions, weights, erow, ep, el,
                uPred, uWeights, uLabels, modeOne[0], modeOne[1], modeOne[2], false);
    }

}
