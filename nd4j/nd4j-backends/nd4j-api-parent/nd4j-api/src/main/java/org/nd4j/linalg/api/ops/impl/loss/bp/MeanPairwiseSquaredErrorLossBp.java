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
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ops.custom.DivideNoNan;
import org.nd4j.linalg.api.ops.impl.reduce.same.Sum;

import java.util.List;

public class MeanPairwiseSquaredErrorLossBp extends BaseLossBp {


    public MeanPairwiseSquaredErrorLossBp(SameDiff sameDiff, LossReduce lossReduce, SDVariable predictions, SDVariable weights, SDVariable labels){
        super(sameDiff, lossReduce,  predictions, weights, labels);
    }

    public MeanPairwiseSquaredErrorLossBp(){ }

    @Override
    public String opName() {
        return "mean_pairwssqerr_loss_grad";
    }

    @Override
    public List<SDVariable> doDiff(List<SDVariable> grad){
        SDVariable predictions = arg(0);
        SDVariable weights = arg(1);
        SDVariable labels = arg(2);
        SDVariable uPred = grad.get(0);
        SDVariable uWeights = grad.get(1);
        SDVariable uLabels = grad.get(2);

        // The pairs are formed inside one example, over every element of it: predictions is
        // [batch, d0, ..., dN], n is the element count of one example and each sum runs over
        // every axis but the batch axis (native meanPairWsSqErr.cpp). Both are graph values,
        // since predictions is routinely an op output whose shape is unknown while the graph
        // is built.
        // kappa2 = 4/(n(n-1)) is dE/dp's scale for E = mean over unordered pairs (native
        // meanPairWsSqErr.cpp: E scale 2/(n(n-1))). An example of one element has no pair, so its
        // loss and every derivative are 0 (divide_no_nan, as native), not 0 * inf.
        SDVariable n = sameDiff.size(predictions).castTo(DataType.DOUBLE)
                .div(sameDiff.sizeAt(predictions, 0).castTo(DataType.DOUBLE));
        SDVariable kappa2 = new DivideNoNan(sameDiff, sameDiff.constant(4.0), n.mul(n.sub(1.0))).outputVariable();
        SDVariable exampleAxes = sameDiff.range(sameDiff.constant(1L),
                sameDiff.rank(predictions).castTo(DataType.INT64), sameDiff.constant(1L), DataType.INT64);

        SDVariable diff = predictions.sub(labels);
        SDVariable rowSumDiff = sumOverExample(diff, exampleAxes);
        SDVariable rowSumSq = sumOverExample(diff.mul(diff), exampleAxes);
        // erow = (2/(n(n-1))) * (n*sum(diff^2) - sum(diff)^2); native meanPairWsSqErr.cpp
        SDVariable erow = rowSumSq.mul(n).sub(rowSumDiff.mul(rowSumDiff)).mul(kappa2.mul(0.5));
        // ep = dErow/dPredictions = kappa2*(n*diff - rowSumDiff), broadcast back over the row
        SDVariable ep = diff.mul(n).sub(rowSumDiff).mul(kappa2);
        SDVariable el = ep.neg();

        SDVariable onesPred = sameDiff.onesLike(predictions);
        SDVariable v = uPred.sub(uLabels);
        SDVariable weightedV = weights.mul(onesPred).mul(v);
        // second derivative of erow through its own internal row-sum needs the same "n*x -
        // broadcast(rowSum(x))" centering that produced ep from diff, now applied to weightsBroad*v.
        SDVariable rowCentered = weightedV.mul(n).sub(sumOverExample(weightedV, exampleAxes)).mul(kappa2);
        SDVariable ubWFull = uWeights.mul(onesPred);

        SDVariable outP1 = rowCentered.add(ep.mul(ubWFull));
        SDVariable outL1 = outP1.neg();
        SDVariable outW1 = reduceToShapeOf(predictions, weights, v.mul(ep));

        // erow keeps dims (sumOverExample): it stays at predictions' own rank, never reduced
        // to rank 1 regardless of what that rank is, so eRankTiedToPredictionsRank=false.
        return applyLossReduceSecondOrder(lossReduce, predictions, weights, erow, ep, el,
                uPred, uWeights, uLabels, outP1, outW1, outL1, false);
    }

    /** Sum over every axis of one example (all but the batch axis), keeping the reduced axes. */
    private SDVariable sumOverExample(SDVariable x, SDVariable exampleAxes) {
        return new Sum(sameDiff, x, exampleAxes, true).outputVariable();
    }
}
