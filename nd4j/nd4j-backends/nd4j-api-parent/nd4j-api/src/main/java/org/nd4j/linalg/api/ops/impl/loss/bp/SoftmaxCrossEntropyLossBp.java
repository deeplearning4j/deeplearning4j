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
import org.nd4j.common.base.Preconditions;
import org.nd4j.linalg.api.buffer.DataType;

import java.util.Arrays;
import java.util.List;


@NoArgsConstructor
public class SoftmaxCrossEntropyLossBp extends BaseLossBp {
    private double labelSmoothing = 0.0;

    public SoftmaxCrossEntropyLossBp(SameDiff sameDiff, LossReduce lossReduce, SDVariable logits, SDVariable weights, SDVariable labels,
                                     double labelSmoothing) {
        super(sameDiff, lossReduce, logits, weights, labels);
        this.labelSmoothing = labelSmoothing;
        tArguments.add(labelSmoothing);
    }


    @Override
    public String opName() {
        return "softmax_cross_entropy_loss_grad";
    }

    @Override
    public void configureFromArguments() {
        // Same fix as the forward SoftmaxCrossEntropyLoss.configureFromArguments(): labelSmoothing
        // is reset to its field default by the generic property-restore path (DifferentialFunction.
        // setPropertiesForFunction logs "No fields found for property name labelsSmoothing" for this
        // op family - a stale TF-import property name that never matches this field - silently
        // leaving the field at 0.0 after any deserialize/reconfigure round trip), but tArguments
        // (used directly for native dispatch) is unaffected, so re-deriving the field from it here
        // keeps doDiff's labelSmoothing-dependent formulas in sync with what the native op actually ran.
        super.configureFromArguments();
        if (!tArguments.isEmpty()) {
            this.labelSmoothing = tArguments.get(tArguments.size() - 1);
        }
    }

    @Override
    public List<SDVariable> doDiff(List<SDVariable> grad){
        if (!tArguments.isEmpty()) {
            this.labelSmoothing = tArguments.get(tArguments.size() - 1);
        }
        SDVariable predictions = arg(0);
        SDVariable weights = arg(1);
        SDVariable labels = arg(2);
        SDVariable uPred = grad.get(0);
        SDVariable uWeights = grad.get(1);
        SDVariable uLabels = grad.get(2);

        // numClasses = predictions' own class-axis extent, read as a graph value via sizeAt
        // (lazily, only inside the labelSmoothing!=0 branch) rather than a Java double computed
        // from a static shape read - the original eager read NPE'd even when labelSmoothing==0,
        // since it ran unconditionally before the ternary that was the only thing using it.
        SDVariable newLabels = labelSmoothing == 0.0 ? labels
                : labels.mul(1.0 - labelSmoothing).add(
                        sameDiff.constant(labelSmoothing).div(sameDiff.sizeAt(predictions, 1).castTo(DataType.DOUBLE)));
        SDVariable softmax = sameDiff.nn().softmax(predictions, -1);
        SDVariable logSoftmax = sameDiff.nn().logSoftmax(predictions, -1);
        SDVariable labelSum = newLabels.sum(true, -1);

        SDVariable ep = softmax.mul(labelSum).sub(newLabels);
        SDVariable el = logSoftmax.mul(-(1.0 - labelSmoothing));
        SDVariable erow = newLabels.mul(logSoftmax.neg()).sum(false, -1);

        // weights (and uWeights) broadcast only against erow's own per-loss shape (predictions'
        // shape with the class axis removed - softmaxCrossEntropy.cpp:329), never against
        // predictions directly: a plain weights.mul(onesLike(predictions)) breaks (broadcast
        // error, or silently wrong values) for any admitted weight shape lower-rank than
        // predictions, e.g. [N] weights with [N,C] logits. weightsAtPredictionsShape matches weights
        // to erow's shape first (flattening when erow is rank 1, exactly like normalizeLossWeights),
        // then re-expands the removed class axis as a trailing unit dim before broadcasting up to
        // predictions' own shape - mirrors softmaxCrossEntropy.cpp:436-450.
        SDVariable weightsFull = weightsAtPredictionsShape(predictions, erow, weights, true);
        SDVariable ubWFull = weightsAtPredictionsShape(predictions, erow, uWeights, true);

        SDVariable q = weightsFull.mul(uPred).mul(labelSum);
        SDVariable jvpSmQ = softmax.mul(q.sub(q.mul(softmax).sum(true, -1)));
        SDVariable s = weightsFull.mul(uLabels);
        SDVariable jvpLogS = s.sub(softmax.mul(s.sum(true, -1)));

        SDVariable outP1 = jvpSmQ.add(ep.mul(ubWFull)).sub(jvpLogS.mul(1.0 - labelSmoothing));
        // outL1's jvp term is the P-output's (ep's) Jacobian w.r.t. labels - ep depends on
        // newLabels, el does not - so it is contracted with ep's own output cotangent uPred,
        // not uLabels (uLabels pairs with el's Jacobian w.r.t. labels, which is zero).
        SDVariable wUp = weightsFull.mul(uPred);
        SDVariable outL1 = wUp.sub(softmax.mul(wUp).sum(true, -1)).mul(-(1.0 - labelSmoothing))
                .sub(logSoftmax.mul(ubWFull).mul(1.0 - labelSmoothing));
        // outW1 must reduce back down to weights' ORIGINAL shape through erow's per-loss shape (the
        // exact inverse of weightsAtPredictionsShape above), not straight against predictions -
        // otherwise the broadcast-backward axes are computed against the wrong (predictions') shape
        // and either throw or silently sum over the wrong axes whenever erow's shape differs from
        // predictions'.
        SDVariable outW1 = reduceToWeightShapeThroughLossAxis(predictions, erow, weights,
                ep.mul(uPred).add(el.mul(uLabels)), true);

        // erow fully reduces predictions' class axis (keepDims=false): its rank is always
        // predictions' rank - 1, so it is rank 1 exactly when predictions is rank 2 - matching
        // the native per-loss shape (softmaxCrossEntropy.cpp normalizeLossWeights), which is
        // *not* rank 1 for the rank>2 logits ([B,T,C] etc.) the native op also accepts. Passing
        // true here (not a hardcoded eRankOne) lets applyLossReduceSecondOrder derive that
        // rank-1-ness from predictions' own rank per call, then flatten any admissible weight
        // shape ([N,1]/[1,N], or anything else valid against a rank-1 E) down to that shape
        // exactly when it actually applies, instead of unconditionally.
        return applyLossReduceSecondOrder(lossReduce, predictions, weights, erow, ep, el,
                uPred, uWeights, uLabels, outP1, outW1, outL1, true);
    }

    @Override
    public List<DataType> calculateOutputDataTypes(List<DataType> inputDataTypes){
        Preconditions.checkState(inputDataTypes != null && (inputDataTypes.size() == 2 || inputDataTypes.size() == 3),
                "Expected 2 or 3 input datatypes for %s, got %s", getClass(), inputDataTypes);

        return Arrays.asList(inputDataTypes.get(0), inputDataTypes.get(1), inputDataTypes.get(2));    //Same as predictions
    }
}
