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

import lombok.Getter;
import lombok.NonNull;
import lombok.Setter;
import org.nd4j.autodiff.loss.LossReduce;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.common.base.Preconditions;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.api.ops.impl.transforms.pairwise.arithmetic.bp.AddBpOp;

import java.util.Arrays;
import java.util.List;

public abstract class BaseLossBp extends DynamicCustomOp {

    @Getter
    @Setter
    protected LossReduce lossReduce;

    public BaseLossBp(@NonNull SameDiff sameDiff, @NonNull LossReduce lossReduce, @NonNull SDVariable predictions, @NonNull SDVariable weights,
                      @NonNull SDVariable labels){
        super(null, sameDiff, new SDVariable[]{predictions, weights, labels});
        this.lossReduce = lossReduce;
        addArgs();
    }

    protected BaseLossBp(){ }

    protected void addArgs(){
        iArguments.clear();
        tArguments.clear();
        addIArgument(lossReduce.ordinal()); //Ops: 0 - "none"; 1 - "weighted_sum";  2 - "weighted_mean";  3 - "weighted_sum_by_nonzero_weights"
    }

    public abstract String opName();

    @Override
    public int getNumOutputs(){
        return 3;
    }

    @Override
    public List<DataType> calculateOutputDataTypes(List<DataType> inputDataTypes){
        Preconditions.checkState(inputDataTypes.get(0).isFPType(), "Input 0 (predictions) must be a floating point type; inputs datatypes are %s for %s",
                inputDataTypes, getClass());
        DataType dt0 = inputDataTypes.get(0);
        DataType dt1 = arg(1).dataType();
        DataType dt2 = arg(2).dataType();
        if(!dt1.isFPType())
            dt1 = dt0;
        if(!dt2.isFPType())
            dt2 = dt0;
        return Arrays.asList(dt0, dt1, dt2);
    }

    @Override
    public List<SDVariable> doDiff(List<SDVariable> grad){
        throw new UnsupportedOperationException("Differentiation of " + getClass().getName() + " not supported");
    }

    /**
     * Adjoint of broadcasting {@code weights} up to {@code shapeTemplate}'s shape: reduces an array shaped
     * like {@code shapeTemplate} back down to {@code weights}' own (possibly scalar, possibly lower-rank)
     * shape, matching exactly how the native "_grad" ops reduce dL/dweights over the axes weights were
     * broadcast across (ShapeUtils::evalBroadcastBackwardAxis). add_bp's two outputs are literally
     * "reduce the upstream gradient to x's shape" / "...to y's shape" since add's own local gradient is 1,
     * so passing (shapeTemplate, weights, x) through it is a ready-made broadcast-reduce-sum.
     */
    protected SDVariable reduceToShapeOf(SDVariable shapeTemplate, SDVariable weights, SDVariable x){
        return new AddBpOp(sameDiff, shapeTemplate, weights, x).outputs().get(1);
    }

    /**
     * Match the loss op's per-example weight interpretation when its class-axis reduction turns
     * a rank-2 row/column vector into a rank-1 loss vector. A trailing singleton column cannot be
     * broadcast directly against that vector: ordinary right-aligned broadcasting would pair
     * every weight with every example instead of preserving the example axis.
     *
     * Mirrors softmaxCrossEntropy.cpp's normalizeLossWeights exactly: when E is rank 1, flatten
     * weights unconditionally - exact for scalar, [N], [N,1], [1,N] and [1,1] alike, since those
     * are the only shapes valid against a rank-1 E (length 1 or N). Everything else (E not rank 1)
     * passes weights through to the standard broadcast below, matching native tiling. Deliberately
     * does NOT consult weights.getShape(): that is null whenever weights is an ARRAY-typed op
     * output, and gating the flatten on a static shape that is routinely absent silently restores
     * the outer-product bug this unconditional flatten avoids.
     *
     * E is rank 1 exactly when predictions is rank 2, and only for a caller whose E is tied to
     * predictions' rank by construction (eRankTiedToPredictionsRank: softmax cross-entropy's erow,
     * sum(..., keepDims=false) over the class axis). Every other caller's E keeps predictions' own
     * rank, so its weights pass through. predictions' rank is read from its static shape when it has
     * one; an ARRAY-typed op output has none, and then the same decision is made in the graph from
     * the rank at execution ({@link #weightsAtRuntimeLossShape}).
     */
    private SDVariable weightsAtLossShape(boolean eRankTiedToPredictionsRank, SDVariable predictions, SDVariable E,
                                          SDVariable weights) {
        if (!eRankTiedToPredictionsRank) {
            return weights;
        }
        long[] predictionsShape = predictions.getShape();
        if (predictionsShape != null) {
            return predictionsShape.length == 2 ? weights.reshape(-1) : weights;
        }
        return weightsAtRuntimeLossShape(predictions, E, weights);
    }

    /**
     * {@link #weightsAtLossShape} for predictions whose rank is known only at execution: weights
     * flattened when predictions is rank 2, and otherwise unchanged apart from leading unit axes up to
     * E's rank (which broadcast against E exactly as the original shape does). The target shape is
     * picked out of [length, d0, d1, ...] by a range that selects element 0 (the flattened shape) for
     * rank-2 predictions and elements 1.. (the weights' own shape) for every other rank.
     */
    private SDVariable weightsAtRuntimeLossShape(SDVariable predictions, SDVariable E, SDVariable weights) {
        SDVariable unitAxes = sameDiff.onesLike(E.sum(true)).castTo(weights.dataType());
        SDVariable padded = weights.mul(unitAxes);
        SDVariable paddedShape = sameDiff.shape(padded).castTo(DataType.INT64);
        SDVariable flatShape = sameDiff.expandDims(sameDiff.size(padded).castTo(DataType.INT64), 0);
        SDVariable candidates = sameDiff.concat(0, flatShape, paddedShape);

        SDVariable keepsShape = sameDiff.rank(predictions).castTo(DataType.INT64).eq(2.0)
                .castTo(DataType.INT64).rsub(1.0).castTo(DataType.INT64);
        SDVariable end = keepsShape.mul(sameDiff.rank(padded).castTo(DataType.INT64)).add(1.0)
                .castTo(DataType.INT64);
        SDVariable selected = sameDiff.range(keepsShape, end, sameDiff.constant(1L), DataType.INT64);
        return padded.reshape(sameDiff.gather(candidates, selected, 0));
    }

    private SDVariable reduceToWeightShape(SDVariable lossValues, SDVariable originalWeights,
                                            SDVariable weightsForLoss, SDVariable values) {
        SDVariable reduced = reduceToShapeOf(lossValues, weightsForLoss, values);
        if (weightsForLoss == originalWeights) {
            return reduced;
        }
        long[] originalShape = originalWeights.getShape();
        return originalShape == null ? sameDiff.reshape(reduced, sameDiff.shape(originalWeights))
                : sameDiff.reshape(reduced, originalShape);
    }

    /**
     * weights broadcast up to predictions' own full shape. eRankTiedToPredictionsRank=false callers
     * (cosine distance, mean pairwise, every elementwise loss) already have E at predictions' own
     * rank (keepDims=true reduction, or no reduction at all), so weights broadcasts straight against
     * predictions. eRankTiedToPredictionsRank=true (currently only softmax cross entropy's
     * keepDims=false erow) means E's rank is always predictions' rank minus one - the class axis is
     * removed, not merely sized 1 - so weights must first be matched against E's own (per-loss)
     * shape (flattening when E is rank 1, exactly as normalizeLossWeights does: softmaxCrossEntropy.cpp
     * :73-82), then re-expanded with a trailing unit class axis before the final broadcast against
     * predictions: mirrors softmaxCrossEntropy.cpp:436-450 ({@code "weightsBroad->rankOf() < dLdp->rankOf()"}
     * appends a trailing 1 to weightsBroad, then tiles to dLdp's shape, dLdp being predictions' own
     * shape).
     */
    protected SDVariable weightsAtPredictionsShape(SDVariable predictions, SDVariable E, SDVariable weights,
                                                    boolean eRankTiedToPredictionsRank) {
        SDVariable onesPred = sameDiff.onesLike(predictions);
        if (!eRankTiedToPredictionsRank) {
            return weights.mul(onesPred);
        }
        SDVariable weightsForLoss = weightsAtLossShape(true, predictions, E, weights);
        SDVariable weightsAtE = weightsForLoss.mul(sameDiff.onesLike(E));
        SDVariable weightsExpanded = sameDiff.expandDims(weightsAtE, -1);
        return weightsExpanded.mul(onesPred);
    }

    /**
     * The exact inverse of {@link #weightsAtPredictionsShape}: reduces a value already at
     * predictions' own full shape back down to weights' original shape, going back through E's
     * (per-loss) shape. eRankTiedToPredictionsRank=false routes straight through reduceToShapeOf
     * (unchanged from before this method existed). eRankTiedToPredictionsRank=true first sums over
     * the class axis (the inverse of weightsAtPredictionsShape's expandDims) to land back at E's own
     * shape, then reduceToWeightShape performs the remaining weights-vs-E broadcast reduction and
     * un-flattens back to weights' own metadata shape when it was flattened. Mirrors
     * softmaxCrossEntropy.cpp's dLdw accumulation (assignLossWeightGradient), which likewise reduces
     * the per-logit gradient down to the per-example loss shape before mapping it back to weights.
     */
    protected SDVariable reduceToWeightShapeThroughLossAxis(SDVariable predictions, SDVariable E, SDVariable weights,
                                                              SDVariable valueAtPredictionsShape,
                                                              boolean eRankTiedToPredictionsRank) {
        if (!eRankTiedToPredictionsRank) {
            return reduceToShapeOf(predictions, weights, valueAtPredictionsShape);
        }
        SDVariable weightsForLoss = weightsAtLossShape(true, predictions, E, weights);
        SDVariable valueAtE = valueAtPredictionsShape.sum(false, -1);
        return reduceToWeightShape(E, weights, weightsForLoss, valueAtE);
    }

    /**
     * Single source for the LossReduce-mode second-order correction (NONE/SUM pass mode-1 through
     * unchanged; MEAN_BY_NONZERO_WEIGHT_COUNT divides mode-1 by the frozen nonzero-weight count;
     * MEAN_BY_WEIGHT applies the quotient-rule-squared correction derived from
     * Lscalar = sum(weightsBroad*E)/sum(weightsBroad)). Callers supply the mode-1 (SUM-reduction)
     * second-order result (outP1/outW1/outL1) plus the first-order elementwise building blocks
     * (E, Ep = dE/dPredictions, El = dE/dLabels, all already chain-ruled down to full
     * predictions-shape even when E itself lives at a reduced/per-row shape, e.g. cosine distance or
     * softmax cross-entropy) so the exact same reduction-mode arithmetic serves every loss, whatever
     * its own elementwise formula is. eRankTiedToPredictionsRank tells weightsAtLossShape whether E's
     * rank-1-ness is tied to predictions' own rank by construction (true only for softmax
     * cross-entropy's keepDims=false erow, whose rank is always predictions' rank - 1); every other
     * caller's E keeps predictions' own rank (keepDims=true, or no reduction at all) regardless of
     * what that rank is, so it passes false and its weights are never reshaped.
     */
    protected List<SDVariable> applyLossReduceSecondOrder(LossReduce mode, SDVariable predictions, SDVariable weights,
                                                            SDVariable E, SDVariable Ep, SDVariable El,
                                                            SDVariable uPred, SDVariable uWeights, SDVariable uLabels,
                                                            SDVariable outP1, SDVariable outW1, SDVariable outL1,
                                                            boolean eRankTiedToPredictionsRank){
        if (mode == LossReduce.NONE || mode == LossReduce.SUM) {
            return Arrays.asList(outP1, outW1, outL1);
        }

        SDVariable weightsFull = weightsAtPredictionsShape(predictions, E, weights, eRankTiedToPredictionsRank);

        if (mode == LossReduce.MEAN_BY_NONZERO_WEIGHT_COUNT) {
            // The native grad ops count non-zeros of the weights broadcast to E's own shape (they
            // tile weights through weightsBroad to E before counting), so the count lives at E's
            // shape, not predictions' - the two differ whenever E is itself a reduced/per-row
            // array (e.g. mean pairwise squared error's per-row E). A scalar weight stands for
            // E's element count, which this broadcast reproduces exactly.
            SDVariable weightsForLoss = weightsAtLossShape(eRankTiedToPredictionsRank, predictions, E, weights);
            SDVariable onesECount = sameDiff.onesLike(E);
            SDVariable c = weightsForLoss.mul(onesECount).neq(0.0).castTo(predictions.dataType()).sum();
            // Native weighted reductions use DivideNoNan: with no nonzero weights they select
            // the zero branch. The count is discontinuous in the weights at that point, so its
            // derivative is defined as zero there, while the ordinary quotient derivatives must
            // remain intact on every nonzero-count branch.
            SDVariable zeroCount = c.eq(0.0);
            SDVariable safeCount = c.add(zeroCount.castTo(c.dataType()));
            SDVariable outP = outP1.div(safeCount);
            SDVariable outW = outW1.div(safeCount);
            SDVariable outL = outL1.div(safeCount);
            return Arrays.asList(
                    sameDiff.where(sameDiff.zerosLike(outP), outP, zeroCount),
                    sameDiff.where(sameDiff.zerosLike(outW), outW, zeroCount),
                    sameDiff.where(sameDiff.zerosLike(outL), outL, zeroCount));
        }

        // MEAN_BY_WEIGHT: Lscalar = sum(weightsAtE*E) / S, S = sum(weightsAtE), weightsAtE = weights
        // broadcast to E's own (possibly reduced) shape. dL/dw at E's shape is (E*S - ewSum)/S^2,
        // reduced to weights' shape as (rE - lval*mE)/S; every one of its three building blocks
        // depends on the weights through that 1/S (d(1/S)/dW = -mE/S^2), which is where the
        // -m*gW2Inner (== m*(lval*mE - rE)/S) correction below comes from. The native op uses
        // DivideNoNan for S==0, selecting an explicitly zero, nondifferentiable branch; use a safe
        // denominator while forming the continuous quotient and select zero only on that branch.
        SDVariable weightsForLoss = weightsAtLossShape(eRankTiedToPredictionsRank, predictions, E, weights);
        SDVariable upstreamWeightsForLoss = weightsAtLossShape(eRankTiedToPredictionsRank, predictions, E, uWeights);
        SDVariable onesE = sameDiff.onesLike(E);
        SDVariable weightsAtE = weightsForLoss.mul(onesE);
        SDVariable s = weightsAtE.sum();
        SDVariable zeroDenominator = s.eq(0.0);
        SDVariable safeS = s.add(zeroDenominator.castTo(s.dataType()));
        SDVariable gP1 = weightsFull.mul(Ep);
        SDVariable gL1 = weightsFull.mul(El);
        SDVariable ubWAtE = upstreamWeightsForLoss.mul(onesE);
        SDVariable m = ubWAtE.sum().div(safeS);
        SDVariable ewSum = E.mul(weightsAtE).sum();
        SDVariable lval = ewSum.div(safeS);
        SDVariable rE = reduceToWeightShape(E, weights, weightsForLoss, E);
        SDVariable mE = reduceToWeightShape(E, weights, weightsForLoss, onesE);

        SDVariable outP = outP1.sub(m.mul(gP1)).div(safeS);
        SDVariable outL = outL1.sub(m.mul(gL1)).div(safeS);

        SDVariable gP2 = gP1.div(safeS);
        SDVariable gL2 = gL1.div(safeS);
        SDVariable gW2Inner = E.mul(safeS).sub(ewSum).div(safeS.mul(safeS));
        SDVariable gW2 = reduceToWeightShape(E, weights, weightsForLoss, gW2Inner);
        SDVariable dot2 = gP2.mul(uPred).sum().add(gL2.mul(uLabels).sum()).add(gW2.mul(uWeights).sum());

        SDVariable outW = outW1.sub(dot2.mul(mE)).add(m.mul(lval.mul(mE).sub(rE))).div(safeS);

        return Arrays.asList(
                sameDiff.where(sameDiff.zerosLike(outP), outP, zeroDenominator),
                sameDiff.where(sameDiff.zerosLike(outW), outW, zeroDenominator),
                sameDiff.where(sameDiff.zerosLike(outL), outL, zeroDenominator));
    }

    /**
     * Second-order gradient for the common case: E = phi(predictions, labels) elementwise (same shape
     * as predictions), with no internal axis reduction. Ep/El/Epp/Epl/Ell are phi's own first and
     * second partials (dE/dP, dE/dL, d2E/dP2, d2E/dPdL, d2E/dL2), each a full predictions-shape
     * SDVariable built from existing ops. Mode-1 (SUM) is the Hessian-vector product of
     * Lscalar=sum(weightsBroad*E): outP1 = weightsBroad*(uP*Epp+uL*Epl) + Ep*broadcast(uWeights),
     * outL1 symmetric, outW1 = reduceToShapeOf(Ep*uP+El*uL) -- derived once here and reused by every
     * elementwise loss (absolute difference, hinge, huber, log, log-poisson, mean squared error,
     * sigmoid cross-entropy). E itself is supplied by each caller (E = phi(predictions, labels)),
     * because MEAN_BY_WEIGHT and MEAN_BY_NONZERO_WEIGHT_COUNT read E's own VALUES (sum(E*w),
     * nonzero counts), not merely its shape -- passing predictions there silently computes the
     * wrong scalar loss and the wrong weights gradient.
     */
    protected List<SDVariable> secondOrderElementwiseLoss(SDVariable predictions, SDVariable weights, SDVariable labels,
                                                            List<SDVariable> grad, SDVariable E,
                                                            SDVariable Ep, SDVariable El,
                                                            SDVariable Epp, SDVariable Epl, SDVariable Ell){
        SDVariable uPred = grad.get(0);
        SDVariable uWeights = grad.get(1);
        SDVariable uLabels = grad.get(2);

        SDVariable[] modeOne = elementwiseModeOneSecondOrder(predictions, weights, uPred, uWeights, uLabels, Ep, El, Epp, Epl, Ell);

        // E here is phi(predictions, labels) elementwise, same rank as predictions, never
        // reduced to rank 1, so its rank is not tied to predictions' rank and weights pass through.
        return applyLossReduceSecondOrder(lossReduce, predictions, weights, E, Ep, El,
                uPred, uWeights, uLabels, modeOne[0], modeOne[1], modeOne[2], false);
    }

    /**
     * Mode-SUM (mode-1) second-order result [outP1, outW1, outL1] for a loss whose per-position
     * contribution E is a smooth function of (predictions, labels) with its gradient already
     * chain-ruled down to full predictions-shape (Ep = dE/dPredictions, El = dE/dLabels), even when
     * E itself lives at a coarser/reduced shape (e.g. cosine distance's per-row E). Epp/Epl/Ell are
     * E's own second partials d2E/dP2, d2E/dPdL, d2E/dL2, likewise full predictions-shape. Derived by
     * differentiating dot = sum(weightsBroad*Ep*uPred) + sum(E*broadcast(uWeights)) +
     * sum(weightsBroad*El*uLabels) once more; outW1 does not need Epp/Epl/Ell at all since it is only
     * a single differentiation of the (linear-in-weights) dot w.r.t. weights.
     */
    protected SDVariable[] elementwiseModeOneSecondOrder(SDVariable predictions, SDVariable weights, SDVariable uPred,
                                                           SDVariable uWeights, SDVariable uLabels, SDVariable Ep,
                                                           SDVariable El, SDVariable Epp, SDVariable Epl, SDVariable Ell){
        SDVariable onesPred = sameDiff.onesLike(predictions);
        SDVariable weightsFull = weights.mul(onesPred);
        SDVariable ubWFull = uWeights.mul(onesPred);

        SDVariable outP1 = weightsFull.mul(uPred.mul(Epp).add(uLabels.mul(Epl))).add(Ep.mul(ubWFull));
        SDVariable outL1 = weightsFull.mul(uPred.mul(Epl).add(uLabels.mul(Ell))).add(El.mul(ubWFull));
        SDVariable outW1 = reduceToShapeOf(predictions, weights, Ep.mul(uPred).add(El.mul(uLabels)));

        return new SDVariable[]{outP1, outW1, outL1};
    }
}
