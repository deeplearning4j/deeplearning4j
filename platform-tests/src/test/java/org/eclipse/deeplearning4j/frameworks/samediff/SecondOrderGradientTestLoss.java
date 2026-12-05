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
 *  *  SPDX-License-Identifier: Apache-2.0
 *  *****************************************************************************
 */

package org.eclipse.deeplearning4j.frameworks.samediff;

import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.autodiff.loss.LossReduce;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.validation.GradCheckUtil;
import org.nd4j.linalg.BaseNd4jTestWithBackends;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.impl.loss.bp.AbsoluteDifferenceLossBp;
import org.nd4j.linalg.api.ops.impl.loss.bp.AttentionDistillationLossBp;
import org.nd4j.linalg.api.ops.impl.loss.bp.ContrastiveLossBp;
import org.nd4j.linalg.api.ops.impl.loss.bp.CosineDistanceLossBp;
import org.nd4j.linalg.api.ops.impl.loss.bp.CtcLossBp;
import org.nd4j.linalg.api.ops.impl.loss.bp.DistillationKLLossBp;
import org.nd4j.linalg.api.ops.impl.loss.bp.FeatureDistillationLossBp;
import org.nd4j.linalg.api.ops.impl.loss.bp.HingeLossBp;
import org.nd4j.linalg.api.ops.impl.loss.bp.HuberLossBp;
import org.nd4j.linalg.api.ops.impl.loss.bp.LogLossBp;
import org.nd4j.linalg.api.ops.impl.loss.bp.LogPoissonLossBp;
import org.nd4j.linalg.api.ops.impl.loss.bp.MeanPairwiseSquaredErrorLossBp;
import org.nd4j.linalg.api.ops.impl.loss.bp.MeanSquaredErrorLossBp;
import org.nd4j.linalg.api.ops.impl.loss.bp.SigmoidCrossEntropyLossBp;
import org.nd4j.linalg.api.ops.impl.loss.bp.SoftmaxCrossEntropyLossBp;
import org.nd4j.linalg.api.ops.impl.loss.bp.SoftmaxCrossEntropyWithLogitsLossBp;
import org.nd4j.linalg.api.ops.impl.loss.bp.SparseSoftmaxCrossEntropyLossWithLogitsBp;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.factory.Nd4jBackend;

import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import java.util.Map;
import java.util.function.Supplier;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Second-order gradient checks for every loss backward (Bp) op in
 * {@code org.nd4j.linalg.api.ops.impl.loss.bp}. For each op, builds
 * {@code loss2 = sum(bpOp.outputs() * fixedWeights)} and verifies the analytic
 * second-order {@code doDiff} against GradCheckUtil's numerical second derivative.
 * Input values are fixed and chosen to stay clear of every op's non-smooth kink
 * points so numerical finite differences never straddle a kink.
 */
public class SecondOrderGradientTestLoss extends BaseNd4jTestWithBackends {

    private static final double[][] P23 = {{0.4, -0.6, 0.8}, {-0.3, 0.5, 0.9}};
    private static final double[][] L23 = {{0.1, 0.9, 0.3}, {0.7, 0.2, 0.6}};
    private static final double[][] W1_23 = {{0.3, 0.2, -0.1}, {0.4, -0.2, 0.5}};
    private static final double[][] W3_23 = {{0.25, -0.15, 0.35}, {0.45, 0.1, -0.3}};

    private static final double[][] P23_HUBER = {{0.4, -0.6, 0.8}, {-0.3, 0.5, 0.9}};
    private static final double[][] L23_HUBER = {{2.4, 1.4, 2.8}, {1.7, 2.5, 2.9}};

    private static final double[][] P23_HINGE = {{0.4, -0.6, 0.8}, {-0.3, 0.5, 0.9}};
    private static final double[][] L23_HINGE = {{1, -1, 1}, {-1, 1, 1}};

    private static final double[][] P23_LOG = {{0.3, 0.7, 0.5}, {0.6, 0.2, 0.8}};
    private static final double[][] L23_LOG = {{0.1, 0.9, 0.4}, {0.7, 0.3, 0.6}};

    private static final double[][] P23_LP = {{0.4, -0.6, 0.8}, {-0.3, 0.5, 0.2}};
    private static final double[][] L23_LP = {{2, 3, 1}, {4, 2, 3}};
    // Full-loss targets on both sides of the z > 1 Stirling threshold, including z = 0 (which used to
    // produce 0*log(0)); z = 1 itself is avoided because the term is discontinuous there.
    private static final double[][] L23_LP_FULL = {{0, 0.5, 1.5}, {3, 0.25, 2.5}};

    private static final double[][] P23_COS = {{0.4, -0.6, 0.8}, {-0.3, 0.5, 0.9}};
    private static final double[][] L23_COS = {{0.6, 0.2, -0.4}, {0.5, -0.3, 0.7}};

    private static final double[][] P23_SM = {{0.4, -0.6, 0.8}, {-0.3, 0.5, 0.9}};
    private static final double[][] L23_SM = {{0.2, 0.5, 0.3}, {0.6, 0.1, 0.3}};

    // Rank-3 logits [B=2,T=3,C=4]: erow (sum over the class axis, keepDims=false) is rank 2 [2,3]
    // here, never rank 1, exercising applyLossReduceSecondOrder's eRankOne==false-for-this-rank path
    // with weights shaped [2,1] (broadcasts over T) and [2,3] (E's own shape) alike.
    private static final double[][][] P234_SM = {
            {{0.4, -0.6, 0.8, 0.2}, {-0.3, 0.5, 0.9, -0.1}, {0.1, -0.2, 0.3, 0.6}},
            {{0.5, -0.4, 0.7, -0.2}, {-0.6, 0.3, 0.8, 0.1}, {0.2, 0.4, -0.3, 0.5}}};
    private static final double[][][] L234_SM = {
            {{0.2, 0.3, 0.1, 0.4}, {0.5, 0.1, 0.2, 0.2}, {0.3, 0.3, 0.2, 0.2}},
            {{0.1, 0.4, 0.3, 0.2}, {0.2, 0.2, 0.3, 0.3}, {0.4, 0.1, 0.2, 0.3}}};
    private static final double[][][] W1_234 = {
            {{0.3, -0.2, 0.4, -0.1}, {0.1, -0.3, 0.5, 0.2}, {-0.2, 0.4, -0.1, 0.3}},
            {{0.2, -0.1, 0.3, -0.4}, {-0.3, 0.2, -0.2, 0.5}, {0.4, -0.3, 0.1, -0.2}}};
    private static final double[][][] W3_234 = {
            {{0.25, -0.15, 0.35, -0.05}, {0.15, -0.25, 0.45, 0.1}, {-0.1, 0.3, -0.2, 0.2}},
            {{0.15, -0.05, 0.25, -0.3}, {-0.2, 0.1, -0.15, 0.4}, {0.3, -0.2, 0.05, -0.1}}};

    private static final double[] WSCALAR = {0.6};
    private static final double[] WPEREX = {0.5, -0.8};
    private static final double[] W2SCALAR = {0.37};
    private static final double[] W2PEREX = {0.37, -0.22};

    private static final long[] SCALAR_SHAPE = {1, 1};
    private static final long[] PEREX_SHAPE = {2, 1};
    // Rank-1 [N] and row-vector [1,N] per-example weight shapes, matching softmaxCrossEntropy.cpp
    // normalizeLossWeights' flatten-to-rank-1 path (softmax's per-loss E is rank 1; a rank>1 vector
    // weight, [N,1] or [1,N], is flattened to that rank-1 shape before broadcasting).
    private static final long[] WEIGHT_RANK1_SHAPE = {2};
    private static final long[] WEIGHT_ROW_SHAPE = {1, 2};

    private DataType initialType;

    @BeforeEach
    public void before() {
        initialType = Nd4j.dataType();
        Nd4j.setDataType(DataType.DOUBLE);
    }

    @AfterEach
    public void after() {
        Nd4j.setDataType(initialType);
    }

    @ParameterizedTest(name = "{1}")
    @MethodSource("secondOrderOps")
    public void testSecondOrderGradient(Nd4jBackend backend, String caseName, Supplier<SameDiff> builder) {
        SameDiff sd = builder.get();
        assertTrue(GradCheckUtil.checkGradients(sd, null), "Second-order gradient check failed for " + caseName);
    }

    private static Stream<Arguments> secondOrderOps() {
        List<OpCase> cases = opCases();
        return BACKENDS.stream().flatMap(backend ->
                cases.stream().map(c -> Arguments.of(backend, c.name, c.builder)));
    }

    private static final class OpCase {
        final String name;
        final Supplier<SameDiff> builder;

        OpCase(String name, Supplier<SameDiff> builder) {
            this.name = name;
            this.builder = builder;
        }
    }

    @FunctionalInterface
    private interface LossOp3 {
        List<SDVariable> build(SameDiff sd, LossReduce reduce, SDVariable predictions, SDVariable weights, SDVariable labels);
    }

    private static SameDiff buildLoss3(double[][] predVals, double[][] labelVals, double[][] w1Vals, double[][] w3Vals,
                                        double[] weightVals, long[] weightShape, double[] w2Vals,
                                        LossReduce reduce, LossOp3 opFn) {
        SameDiff sd = SameDiff.create();
        SDVariable predictions = sd.var("predictions", Nd4j.create(predVals));
        SDVariable labels = sd.var("labels", Nd4j.create(labelVals));
        SDVariable weights = sd.var("weights", Nd4j.create(weightVals).reshape(weightShape));
        List<SDVariable> outs = opFn.build(sd, reduce, predictions, weights, labels);
        SDVariable w1 = sd.var("w1", Nd4j.create(w1Vals));
        SDVariable w2 = sd.var("w2", Nd4j.create(w2Vals).reshape(weightShape));
        SDVariable w3 = sd.var("w3", Nd4j.create(w3Vals));
        SDVariable loss = outs.get(0).mul(w1).sum().add(outs.get(1).mul(w2).sum()).add(outs.get(2).mul(w3).sum());
        loss.markAsLoss();
        return sd;
    }

    private static List<OpCase> opCases() {
        List<OpCase> cases = new ArrayList<>();

        cases.add(new OpCase("AbsoluteDifferenceLossBp_NONE_scalarW", () -> buildLoss3(P23, L23, W1_23, W3_23,
                WSCALAR, SCALAR_SHAPE, W2SCALAR, LossReduce.NONE,
                (sd, r, p, w, l) -> new AbsoluteDifferenceLossBp(sd, r, p, w, l).outputs())));
        cases.add(new OpCase("AbsoluteDifferenceLossBp_SUM_perExampleW", () -> buildLoss3(P23, L23, W1_23, W3_23,
                WPEREX, PEREX_SHAPE, W2PEREX, LossReduce.SUM,
                (sd, r, p, w, l) -> new AbsoluteDifferenceLossBp(sd, r, p, w, l).outputs())));
        cases.add(new OpCase("AbsoluteDifferenceLossBp_MEAN_BY_WEIGHT_scalarW", () -> buildLoss3(P23, L23, W1_23, W3_23,
                WSCALAR, SCALAR_SHAPE, W2SCALAR, LossReduce.MEAN_BY_WEIGHT,
                (sd, r, p, w, l) -> new AbsoluteDifferenceLossBp(sd, r, p, w, l).outputs())));
        cases.add(new OpCase("AbsoluteDifferenceLossBp_MEAN_BY_NONZERO_WEIGHT_COUNT_perExampleW", () -> buildLoss3(P23, L23, W1_23, W3_23,
                WPEREX, PEREX_SHAPE, W2PEREX, LossReduce.MEAN_BY_NONZERO_WEIGHT_COUNT,
                (sd, r, p, w, l) -> new AbsoluteDifferenceLossBp(sd, r, p, w, l).outputs())));

        cases.add(new OpCase("HingeLossBp_NONE_perExampleW", () -> buildLoss3(P23_HINGE, L23_HINGE, W1_23, W3_23,
                WPEREX, PEREX_SHAPE, W2PEREX, LossReduce.NONE,
                (sd, r, p, w, l) -> new HingeLossBp(sd, r, p, w, l).outputs())));
        cases.add(new OpCase("HingeLossBp_MEAN_BY_WEIGHT_scalarW", () -> buildLoss3(P23_HINGE, L23_HINGE, W1_23, W3_23,
                WSCALAR, SCALAR_SHAPE, W2SCALAR, LossReduce.MEAN_BY_WEIGHT,
                (sd, r, p, w, l) -> new HingeLossBp(sd, r, p, w, l).outputs())));
        cases.add(new OpCase("HingeLossBp_MEAN_BY_NONZERO_WEIGHT_COUNT_perExampleW", () -> buildLoss3(P23_HINGE, L23_HINGE, W1_23, W3_23,
                WPEREX, PEREX_SHAPE, W2PEREX, LossReduce.MEAN_BY_NONZERO_WEIGHT_COUNT,
                (sd, r, p, w, l) -> new HingeLossBp(sd, r, p, w, l).outputs())));

        cases.add(new OpCase("HuberLossBp_SUM_scalarW", () -> buildLoss3(P23_HUBER, L23_HUBER, W1_23, W3_23,
                WSCALAR, SCALAR_SHAPE, W2SCALAR, LossReduce.SUM,
                (sd, r, p, w, l) -> new HuberLossBp(sd, r, p, w, l, 1.0).outputs())));
        cases.add(new OpCase("HuberLossBp_MEAN_BY_NONZERO_WEIGHT_COUNT_perExampleW", () -> buildLoss3(P23_HUBER, L23_HUBER, W1_23, W3_23,
                WPEREX, PEREX_SHAPE, W2PEREX, LossReduce.MEAN_BY_NONZERO_WEIGHT_COUNT,
                (sd, r, p, w, l) -> new HuberLossBp(sd, r, p, w, l, 1.0).outputs())));
        cases.add(new OpCase("HuberLossBp_MEAN_BY_WEIGHT_scalarW", () -> buildLoss3(P23_HUBER, L23_HUBER, W1_23, W3_23,
                WSCALAR, SCALAR_SHAPE, W2SCALAR, LossReduce.MEAN_BY_WEIGHT,
                (sd, r, p, w, l) -> new HuberLossBp(sd, r, p, w, l, 1.0).outputs())));

        cases.add(new OpCase("LogLossBp_NONE_scalarW", () -> buildLoss3(P23_LOG, L23_LOG, W1_23, W3_23,
                WSCALAR, SCALAR_SHAPE, W2SCALAR, LossReduce.NONE,
                (sd, r, p, w, l) -> new LogLossBp(sd, r, p, w, l, 1e-7).outputs())));
        cases.add(new OpCase("LogLossBp_MEAN_BY_WEIGHT_perExampleW", () -> buildLoss3(P23_LOG, L23_LOG, W1_23, W3_23,
                WPEREX, PEREX_SHAPE, W2PEREX, LossReduce.MEAN_BY_WEIGHT,
                (sd, r, p, w, l) -> new LogLossBp(sd, r, p, w, l, 1e-7).outputs())));
        cases.add(new OpCase("LogLossBp_MEAN_BY_NONZERO_WEIGHT_COUNT_scalarW", () -> buildLoss3(P23_LOG, L23_LOG, W1_23, W3_23,
                WSCALAR, SCALAR_SHAPE, W2SCALAR, LossReduce.MEAN_BY_NONZERO_WEIGHT_COUNT,
                (sd, r, p, w, l) -> new LogLossBp(sd, r, p, w, l, 1e-7).outputs())));

        cases.add(new OpCase("LogPoissonLossBp_SUM_perExampleW", () -> buildLoss3(P23_LP, L23_LP, W1_23, W3_23,
                WPEREX, PEREX_SHAPE, W2PEREX, LossReduce.SUM,
                (sd, r, p, w, l) -> new LogPoissonLossBp(sd, r, p, w, l).outputs())));
        cases.add(new OpCase("LogPoissonLossBp_MEAN_BY_NONZERO_WEIGHT_COUNT_scalarW", () -> buildLoss3(P23_LP, L23_LP, W1_23, W3_23,
                WSCALAR, SCALAR_SHAPE, W2SCALAR, LossReduce.MEAN_BY_NONZERO_WEIGHT_COUNT,
                (sd, r, p, w, l) -> new LogPoissonLossBp(sd, r, p, w, l).outputs())));
        cases.add(new OpCase("LogPoissonLossBp_MEAN_BY_WEIGHT_perExampleW", () -> buildLoss3(P23_LP, L23_LP, W1_23, W3_23,
                WPEREX, PEREX_SHAPE, W2PEREX, LossReduce.MEAN_BY_WEIGHT,
                (sd, r, p, w, l) -> new LogPoissonLossBp(sd, r, p, w, l).outputs())));
        cases.add(new OpCase("LogPoissonLossBp_full_SUM_perExampleW", () -> buildLoss3(P23_LP, L23_LP_FULL, W1_23, W3_23,
                WPEREX, PEREX_SHAPE, W2PEREX, LossReduce.SUM,
                (sd, r, p, w, l) -> new LogPoissonLossBp(sd, r, p, w, l, true).outputs())));
        cases.add(new OpCase("LogPoissonLossBp_full_MEAN_BY_WEIGHT_scalarW", () -> buildLoss3(P23_LP, L23_LP_FULL, W1_23, W3_23,
                WSCALAR, SCALAR_SHAPE, W2SCALAR, LossReduce.MEAN_BY_WEIGHT,
                (sd, r, p, w, l) -> new LogPoissonLossBp(sd, r, p, w, l, true).outputs())));

        cases.add(new OpCase("MeanSquaredErrorLossBp_NONE_scalarW", () -> buildLoss3(P23, L23, W1_23, W3_23,
                WSCALAR, SCALAR_SHAPE, W2SCALAR, LossReduce.NONE,
                (sd, r, p, w, l) -> new MeanSquaredErrorLossBp(sd, r, p, w, l).outputs())));
        cases.add(new OpCase("MeanSquaredErrorLossBp_SUM_perExampleW", () -> buildLoss3(P23, L23, W1_23, W3_23,
                WPEREX, PEREX_SHAPE, W2PEREX, LossReduce.SUM,
                (sd, r, p, w, l) -> new MeanSquaredErrorLossBp(sd, r, p, w, l).outputs())));
        cases.add(new OpCase("MeanSquaredErrorLossBp_MEAN_BY_WEIGHT_scalarW", () -> buildLoss3(P23, L23, W1_23, W3_23,
                WSCALAR, SCALAR_SHAPE, W2SCALAR, LossReduce.MEAN_BY_WEIGHT,
                (sd, r, p, w, l) -> new MeanSquaredErrorLossBp(sd, r, p, w, l).outputs())));
        cases.add(new OpCase("MeanSquaredErrorLossBp_MEAN_BY_NONZERO_WEIGHT_COUNT_perExampleW", () -> buildLoss3(P23, L23, W1_23, W3_23,
                WPEREX, PEREX_SHAPE, W2PEREX, LossReduce.MEAN_BY_NONZERO_WEIGHT_COUNT,
                (sd, r, p, w, l) -> new MeanSquaredErrorLossBp(sd, r, p, w, l).outputs())));

        cases.add(new OpCase("SigmoidCrossEntropyLossBp_NONE_perExampleW", () -> buildLoss3(P23, L23_LOG, W1_23, W3_23,
                WPEREX, PEREX_SHAPE, W2PEREX, LossReduce.NONE,
                (sd, r, p, w, l) -> new SigmoidCrossEntropyLossBp(sd, r, p, w, l, 0.0).outputs())));
        cases.add(new OpCase("SigmoidCrossEntropyLossBp_MEAN_BY_WEIGHT_scalarW_smoothed", () -> buildLoss3(P23, L23_LOG, W1_23, W3_23,
                WSCALAR, SCALAR_SHAPE, W2SCALAR, LossReduce.MEAN_BY_WEIGHT,
                (sd, r, p, w, l) -> new SigmoidCrossEntropyLossBp(sd, r, p, w, l, 0.1).outputs())));
        cases.add(new OpCase("SigmoidCrossEntropyLossBp_MEAN_BY_NONZERO_WEIGHT_COUNT_perExampleW", () -> buildLoss3(P23, L23_LOG, W1_23, W3_23,
                WPEREX, PEREX_SHAPE, W2PEREX, LossReduce.MEAN_BY_NONZERO_WEIGHT_COUNT,
                (sd, r, p, w, l) -> new SigmoidCrossEntropyLossBp(sd, r, p, w, l, 0.0).outputs())));

        cases.add(new OpCase("CosineDistanceLossBp_SUM_scalarW", () -> buildLoss3(P23_COS, L23_COS, W1_23, W3_23,
                WSCALAR, SCALAR_SHAPE, W2SCALAR, LossReduce.SUM,
                (sd, r, p, w, l) -> new CosineDistanceLossBp(sd, r, p, w, l, 1).outputs())));
        cases.add(new OpCase("CosineDistanceLossBp_MEAN_BY_WEIGHT_perExampleW", () -> buildLoss3(P23_COS, L23_COS, W1_23, W3_23,
                WPEREX, PEREX_SHAPE, W2PEREX, LossReduce.MEAN_BY_WEIGHT,
                (sd, r, p, w, l) -> new CosineDistanceLossBp(sd, r, p, w, l, 1).outputs())));
        cases.add(new OpCase("CosineDistanceLossBp_MEAN_BY_NONZERO_WEIGHT_COUNT_scalarW", () -> buildLoss3(P23_COS, L23_COS, W1_23, W3_23,
                WSCALAR, SCALAR_SHAPE, W2SCALAR, LossReduce.MEAN_BY_NONZERO_WEIGHT_COUNT,
                (sd, r, p, w, l) -> new CosineDistanceLossBp(sd, r, p, w, l, 1).outputs())));

        cases.add(new OpCase("MeanPairwiseSquaredErrorLossBp_SUM_perExampleW", () -> buildLoss3(P23, L23, W1_23, W3_23,
                WPEREX, PEREX_SHAPE, W2PEREX, LossReduce.SUM,
                (sd, r, p, w, l) -> new MeanPairwiseSquaredErrorLossBp(sd, r, p, w, l).outputs())));
        cases.add(new OpCase("MeanPairwiseSquaredErrorLossBp_MEAN_BY_NONZERO_WEIGHT_COUNT_scalarW", () -> buildLoss3(P23, L23, W1_23, W3_23,
                WSCALAR, SCALAR_SHAPE, W2SCALAR, LossReduce.MEAN_BY_NONZERO_WEIGHT_COUNT,
                (sd, r, p, w, l) -> new MeanPairwiseSquaredErrorLossBp(sd, r, p, w, l).outputs())));
        cases.add(new OpCase("MeanPairwiseSquaredErrorLossBp_MEAN_BY_WEIGHT_perExampleW", () -> buildLoss3(P23, L23, W1_23, W3_23,
                WPEREX, PEREX_SHAPE, W2PEREX, LossReduce.MEAN_BY_WEIGHT,
                (sd, r, p, w, l) -> new MeanPairwiseSquaredErrorLossBp(sd, r, p, w, l).outputs())));

        cases.add(new OpCase("SoftmaxCrossEntropyLossBp_SUM_scalarW", () -> buildLoss3(P23_SM, L23_SM, W1_23, W3_23,
                WSCALAR, SCALAR_SHAPE, W2SCALAR, LossReduce.SUM,
                (sd, r, p, w, l) -> new SoftmaxCrossEntropyLossBp(sd, r, p, w, l, 0.0).outputs())));
        cases.add(new OpCase("SoftmaxCrossEntropyLossBp_MEAN_BY_WEIGHT_perExampleW_smoothed", () -> buildLoss3(P23_SM, L23_SM, W1_23, W3_23,
                WPEREX, PEREX_SHAPE, W2PEREX, LossReduce.MEAN_BY_WEIGHT,
                (sd, r, p, w, l) -> new SoftmaxCrossEntropyLossBp(sd, r, p, w, l, 0.1).outputs())));
        cases.add(new OpCase("SoftmaxCrossEntropyLossBp_MEAN_BY_NONZERO_WEIGHT_COUNT_scalarW", () -> buildLoss3(P23_SM, L23_SM, W1_23, W3_23,
                WSCALAR, SCALAR_SHAPE, W2SCALAR, LossReduce.MEAN_BY_NONZERO_WEIGHT_COUNT,
                (sd, r, p, w, l) -> new SoftmaxCrossEntropyLossBp(sd, r, p, w, l, 0.0).outputs())));

        // Weight-shape coverage for applyLossReduceSecondOrder's eRankOne flatten path: softmax's
        // per-loss E is rank 1, so each of weights' admissible shapes (rank-1 [N], and the rank>1
        // vectors [N,1]/[1,N] that normalizeLossWeights flattens to rank 1) must be exercised under
        // both weighted-reduction modes.
        cases.add(new OpCase("SoftmaxCrossEntropyLossBp_MEAN_BY_WEIGHT_rank1W_smoothed", () -> buildLoss3(P23_SM, L23_SM, W1_23, W3_23,
                WPEREX, WEIGHT_RANK1_SHAPE, W2PEREX, LossReduce.MEAN_BY_WEIGHT,
                (sd, r, p, w, l) -> new SoftmaxCrossEntropyLossBp(sd, r, p, w, l, 0.1).outputs())));
        cases.add(new OpCase("SoftmaxCrossEntropyLossBp_MEAN_BY_NONZERO_WEIGHT_COUNT_rank1W_smoothed", () -> buildLoss3(P23_SM, L23_SM, W1_23, W3_23,
                WPEREX, WEIGHT_RANK1_SHAPE, W2PEREX, LossReduce.MEAN_BY_NONZERO_WEIGHT_COUNT,
                (sd, r, p, w, l) -> new SoftmaxCrossEntropyLossBp(sd, r, p, w, l, 0.1).outputs())));
        cases.add(new OpCase("SoftmaxCrossEntropyLossBp_MEAN_BY_WEIGHT_colW_smoothed", () -> buildLoss3(P23_SM, L23_SM, W1_23, W3_23,
                WPEREX, PEREX_SHAPE, W2PEREX, LossReduce.MEAN_BY_WEIGHT,
                (sd, r, p, w, l) -> new SoftmaxCrossEntropyLossBp(sd, r, p, w, l, 0.1).outputs())));
        cases.add(new OpCase("SoftmaxCrossEntropyLossBp_MEAN_BY_NONZERO_WEIGHT_COUNT_colW_smoothed", () -> buildLoss3(P23_SM, L23_SM, W1_23, W3_23,
                WPEREX, PEREX_SHAPE, W2PEREX, LossReduce.MEAN_BY_NONZERO_WEIGHT_COUNT,
                (sd, r, p, w, l) -> new SoftmaxCrossEntropyLossBp(sd, r, p, w, l, 0.1).outputs())));
        cases.add(new OpCase("SoftmaxCrossEntropyLossBp_MEAN_BY_WEIGHT_rowW_smoothed", () -> buildLoss3(P23_SM, L23_SM, W1_23, W3_23,
                WPEREX, WEIGHT_ROW_SHAPE, W2PEREX, LossReduce.MEAN_BY_WEIGHT,
                (sd, r, p, w, l) -> new SoftmaxCrossEntropyLossBp(sd, r, p, w, l, 0.1).outputs())));
        cases.add(new OpCase("SoftmaxCrossEntropyLossBp_MEAN_BY_NONZERO_WEIGHT_COUNT_rowW_smoothed", () -> buildLoss3(P23_SM, L23_SM, W1_23, W3_23,
                WPEREX, WEIGHT_ROW_SHAPE, W2PEREX, LossReduce.MEAN_BY_NONZERO_WEIGHT_COUNT,
                (sd, r, p, w, l) -> new SoftmaxCrossEntropyLossBp(sd, r, p, w, l, 0.1).outputs())));

        // weightsAtPredictionsShape / reduceToWeightShapeThroughLossAxis coverage: every admissible
        // weights shape for rank-2 logits (scalar, [2], [2,1], [1,2]) under every reduction mode,
        // smoothed - including SUM, which previously only exercised scalar weights and never went
        // through the erow-shape flatten+expand path at all for a non-scalar weight.
        cases.add(new OpCase("SoftmaxCrossEntropyLossBp_MEAN_BY_WEIGHT_scalarW_smoothed", () -> buildLoss3(P23_SM, L23_SM, W1_23, W3_23,
                WSCALAR, SCALAR_SHAPE, W2SCALAR, LossReduce.MEAN_BY_WEIGHT,
                (sd, r, p, w, l) -> new SoftmaxCrossEntropyLossBp(sd, r, p, w, l, 0.1).outputs())));
        cases.add(new OpCase("SoftmaxCrossEntropyLossBp_MEAN_BY_NONZERO_WEIGHT_COUNT_scalarW_smoothed", () -> buildLoss3(P23_SM, L23_SM, W1_23, W3_23,
                WSCALAR, SCALAR_SHAPE, W2SCALAR, LossReduce.MEAN_BY_NONZERO_WEIGHT_COUNT,
                (sd, r, p, w, l) -> new SoftmaxCrossEntropyLossBp(sd, r, p, w, l, 0.1).outputs())));
        cases.add(new OpCase("SoftmaxCrossEntropyLossBp_SUM_scalarW_smoothed", () -> buildLoss3(P23_SM, L23_SM, W1_23, W3_23,
                WSCALAR, SCALAR_SHAPE, W2SCALAR, LossReduce.SUM,
                (sd, r, p, w, l) -> new SoftmaxCrossEntropyLossBp(sd, r, p, w, l, 0.1).outputs())));
        cases.add(new OpCase("SoftmaxCrossEntropyLossBp_SUM_rank1W_smoothed", () -> buildLoss3(P23_SM, L23_SM, W1_23, W3_23,
                WPEREX, WEIGHT_RANK1_SHAPE, W2PEREX, LossReduce.SUM,
                (sd, r, p, w, l) -> new SoftmaxCrossEntropyLossBp(sd, r, p, w, l, 0.1).outputs())));
        cases.add(new OpCase("SoftmaxCrossEntropyLossBp_SUM_colW_smoothed", () -> buildLoss3(P23_SM, L23_SM, W1_23, W3_23,
                WPEREX, PEREX_SHAPE, W2PEREX, LossReduce.SUM,
                (sd, r, p, w, l) -> new SoftmaxCrossEntropyLossBp(sd, r, p, w, l, 0.1).outputs())));
        cases.add(new OpCase("SoftmaxCrossEntropyLossBp_SUM_rowW_smoothed", () -> buildLoss3(P23_SM, L23_SM, W1_23, W3_23,
                WPEREX, WEIGHT_ROW_SHAPE, W2PEREX, LossReduce.SUM,
                (sd, r, p, w, l) -> new SoftmaxCrossEntropyLossBp(sd, r, p, w, l, 0.1).outputs())));

        // Rank>2 logits ([2,3,4]): erow is rank 2 here, not rank 1, so applyLossReduceSecondOrder
        // must derive eRankOne=false from predictions' own rank (3) rather than from "this is
        // softmax" - weights [2,1] and [2,3] both broadcast directly against E's [2,3] shape and
        // must NOT be flattened to rank 1 (the pre-fix bug: a hardcoded eRankOne=true flattened
        // [2,1] to [2], which right-aligns as [1,2] against [2,3] - wrong axis entirely).
        cases.add(new OpCase("SoftmaxCrossEntropyLossBp_MEAN_BY_WEIGHT_rank3Predictions_colW", () -> buildSoftmaxRank3(
                new double[]{0.4, -0.3}, new long[]{2, 1}, new double[]{0.37, -0.22}, LossReduce.MEAN_BY_WEIGHT)));
        cases.add(new OpCase("SoftmaxCrossEntropyLossBp_MEAN_BY_WEIGHT_rank3Predictions_fullW", () -> buildSoftmaxRank3(
                new double[]{0.3, -0.2, 0.4, 0.1, -0.3, 0.5}, new long[]{2, 3},
                new double[]{0.3, -0.1, 0.2, -0.3, 0.4, -0.2}, LossReduce.MEAN_BY_WEIGHT)));

        // Remaining modes for colW/fullW, plus the rest of the rank-3 weight-shape matrix (scalar,
        // [1,3] - broadcasts over B only - and [3] - broadcasts over both B and T, right-aligned
        // against erow's [2,3]) under every reduction mode. weightsAtPredictionsShape must NOT
        // flatten any of these (eRankOne is false whenever predictions rank > 2), only broadcast
        // them to erow's own [2,3] shape before re-expanding the class axis.
        cases.add(new OpCase("SoftmaxCrossEntropyLossBp_MEAN_BY_NONZERO_WEIGHT_COUNT_rank3Predictions_colW", () -> buildSoftmaxRank3(
                new double[]{0.4, -0.3}, new long[]{2, 1}, new double[]{0.37, -0.22}, LossReduce.MEAN_BY_NONZERO_WEIGHT_COUNT)));
        cases.add(new OpCase("SoftmaxCrossEntropyLossBp_SUM_rank3Predictions_colW", () -> buildSoftmaxRank3(
                new double[]{0.4, -0.3}, new long[]{2, 1}, new double[]{0.37, -0.22}, LossReduce.SUM)));
        cases.add(new OpCase("SoftmaxCrossEntropyLossBp_MEAN_BY_NONZERO_WEIGHT_COUNT_rank3Predictions_fullW", () -> buildSoftmaxRank3(
                new double[]{0.3, -0.2, 0.4, 0.1, -0.3, 0.5}, new long[]{2, 3},
                new double[]{0.3, -0.1, 0.2, -0.3, 0.4, -0.2}, LossReduce.MEAN_BY_NONZERO_WEIGHT_COUNT)));
        cases.add(new OpCase("SoftmaxCrossEntropyLossBp_SUM_rank3Predictions_fullW", () -> buildSoftmaxRank3(
                new double[]{0.3, -0.2, 0.4, 0.1, -0.3, 0.5}, new long[]{2, 3},
                new double[]{0.3, -0.1, 0.2, -0.3, 0.4, -0.2}, LossReduce.SUM)));
        cases.add(new OpCase("SoftmaxCrossEntropyLossBp_MEAN_BY_WEIGHT_rank3Predictions_scalarW", () -> buildSoftmaxRank3(
                WSCALAR, SCALAR_SHAPE, W2SCALAR, LossReduce.MEAN_BY_WEIGHT)));
        cases.add(new OpCase("SoftmaxCrossEntropyLossBp_MEAN_BY_NONZERO_WEIGHT_COUNT_rank3Predictions_scalarW", () -> buildSoftmaxRank3(
                WSCALAR, SCALAR_SHAPE, W2SCALAR, LossReduce.MEAN_BY_NONZERO_WEIGHT_COUNT)));
        cases.add(new OpCase("SoftmaxCrossEntropyLossBp_SUM_rank3Predictions_scalarW", () -> buildSoftmaxRank3(
                WSCALAR, SCALAR_SHAPE, W2SCALAR, LossReduce.SUM)));
        cases.add(new OpCase("SoftmaxCrossEntropyLossBp_MEAN_BY_WEIGHT_rank3Predictions_rowW", () -> buildSoftmaxRank3(
                new double[]{0.4, -0.3, 0.2}, new long[]{1, 3}, new double[]{0.37, -0.22, 0.15}, LossReduce.MEAN_BY_WEIGHT)));
        cases.add(new OpCase("SoftmaxCrossEntropyLossBp_MEAN_BY_NONZERO_WEIGHT_COUNT_rank3Predictions_rowW", () -> buildSoftmaxRank3(
                new double[]{0.4, -0.3, 0.2}, new long[]{1, 3}, new double[]{0.37, -0.22, 0.15}, LossReduce.MEAN_BY_NONZERO_WEIGHT_COUNT)));
        cases.add(new OpCase("SoftmaxCrossEntropyLossBp_SUM_rank3Predictions_rowW", () -> buildSoftmaxRank3(
                new double[]{0.4, -0.3, 0.2}, new long[]{1, 3}, new double[]{0.37, -0.22, 0.15}, LossReduce.SUM)));
        cases.add(new OpCase("SoftmaxCrossEntropyLossBp_MEAN_BY_WEIGHT_rank3Predictions_rank1W", () -> buildSoftmaxRank3(
                new double[]{0.4, -0.3, 0.2}, new long[]{3}, new double[]{0.37, -0.22, 0.15}, LossReduce.MEAN_BY_WEIGHT)));
        cases.add(new OpCase("SoftmaxCrossEntropyLossBp_MEAN_BY_NONZERO_WEIGHT_COUNT_rank3Predictions_rank1W", () -> buildSoftmaxRank3(
                new double[]{0.4, -0.3, 0.2}, new long[]{3}, new double[]{0.37, -0.22, 0.15}, LossReduce.MEAN_BY_NONZERO_WEIGHT_COUNT)));
        cases.add(new OpCase("SoftmaxCrossEntropyLossBp_SUM_rank3Predictions_rank1W", () -> buildSoftmaxRank3(
                new double[]{0.4, -0.3, 0.2}, new long[]{3}, new double[]{0.37, -0.22, 0.15}, LossReduce.SUM)));

        // Rank-2 predictions (static, so eRankOne is still derivable), but weights is itself an
        // ARRAY-typed op output (identity via mul(1.0)) with no static shape. weightsAtLossShape
        // must flatten unconditionally on eRankOne alone - the pre-fix bug consulted
        // weights.getShape() (always null here) and silently skipped the flatten, restoring the
        // outer-product bug for exactly this (very common: weights computed, not literal) case.
        cases.add(new OpCase("SoftmaxCrossEntropyLossBp_MEAN_BY_WEIGHT_arrayWeights",
                () -> buildSoftmaxArrayWeights(LossReduce.MEAN_BY_WEIGHT)));
        cases.add(new OpCase("SoftmaxCrossEntropyLossBp_MEAN_BY_NONZERO_WEIGHT_COUNT_arrayWeights",
                () -> buildSoftmaxArrayWeights(LossReduce.MEAN_BY_NONZERO_WEIGHT_COUNT)));

        cases.add(new OpCase("SoftmaxCrossEntropyWithLogitsLossBp", SecondOrderGradientTestLoss::buildSoftmaxCEWithLogits));
        cases.add(new OpCase("SparseSoftmaxCrossEntropyLossWithLogitsBp", SecondOrderGradientTestLoss::buildSparseSoftmaxCEWithLogits));
        cases.add(new OpCase("ContrastiveLossBp", SecondOrderGradientTestLoss::buildContrastive));
        cases.add(new OpCase("AttentionDistillationLossBp_equalHeads", SecondOrderGradientTestLoss::buildAttentionDistillationEqualHeads));
        cases.add(new OpCase("AttentionDistillationLossBp_groupedHeads", SecondOrderGradientTestLoss::buildAttentionDistillationGroupedHeads));
        cases.add(new OpCase("DistillationKLLossBp", SecondOrderGradientTestLoss::buildDistillationKL));
        cases.add(new OpCase("DistillationKLLossBp_hardLabels", SecondOrderGradientTestLoss::buildDistillationKLHardLabels));
        cases.add(new OpCase("FeatureDistillationLossBp", SecondOrderGradientTestLoss::buildFeatureDistillation));
        cases.add(new OpCase("FeatureDistillationLossBp_projection", SecondOrderGradientTestLoss::buildFeatureDistillationProjection));
        cases.add(new OpCase("CtcLossBp", SecondOrderGradientTestLoss::buildCtc));
        cases.add(new OpCase("CtcLossBp_blankIndexNonZero", SecondOrderGradientTestLoss::buildCtcBlankIndexNonZero));
        cases.add(new OpCase("CtcLossBp_perElementLengths", SecondOrderGradientTestLoss::buildCtcPerElementLengths));

        cases.add(new OpCase("MeanPairwiseSquaredErrorLossBp_arrayInput", SecondOrderGradientTestLoss::buildMeanPairwiseSquaredErrorLossBpArrayInput));
        cases.add(new OpCase("SoftmaxCrossEntropyLossBp_arrayInput", SecondOrderGradientTestLoss::buildSoftmaxCrossEntropyLossBpArrayInput));
        cases.add(new OpCase("ContrastiveLossBp_arrayInput", SecondOrderGradientTestLoss::buildContrastiveArrayInput));
        cases.add(new OpCase("AttentionDistillationLossBp_arrayInput", SecondOrderGradientTestLoss::buildAttentionDistillationArrayInput));
        cases.add(new OpCase("DistillationKLLossBp_arrayInput", SecondOrderGradientTestLoss::buildDistillationKLArrayInput));
        cases.add(new OpCase("FeatureDistillationLossBp_arrayInput", SecondOrderGradientTestLoss::buildFeatureDistillationArrayInput));
        cases.add(new OpCase("CtcLossBp_arrayInputLengths", SecondOrderGradientTestLoss::buildCtcArrayInputLengths));
        cases.add(new OpCase("CtcLossBp_arrayInputLogits", SecondOrderGradientTestLoss::buildCtcArrayInputLogits));
        cases.add(new OpCase("CtcLossBp_dynamicTimePlaceholder", SecondOrderGradientTestLoss::buildCtcDynamicTimePlaceholder));
        cases.add(new OpCase("CtcLossBp_mixedLengthIndexDtypes", SecondOrderGradientTestLoss::buildCtcMixedLengthIndexDtypes));

        return cases;
    }

    private static SameDiff buildSoftmaxCEWithLogits() {
        SameDiff sd = SameDiff.create();
        SDVariable logits = sd.var("logits", Nd4j.create(P23_SM));
        SDVariable labels = sd.var("labels", Nd4j.create(L23_SM));
        List<SDVariable> outs = new SoftmaxCrossEntropyWithLogitsLossBp(sd, logits, labels, 1).outputs();
        SDVariable w1 = sd.var("w1", Nd4j.create(W1_23));
        SDVariable w2 = sd.var("w2", Nd4j.create(W3_23));
        SDVariable loss = outs.get(0).mul(w1).sum().add(outs.get(1).mul(w2).sum());
        loss.markAsLoss();
        return sd;
    }

    private static SameDiff buildSparseSoftmaxCEWithLogits() {
        SameDiff sd = SameDiff.create();
        SDVariable logits = sd.var("logits", Nd4j.create(P23_SM));
        // Class indices are integer per the sparse CE op's own contract (native
        // DECLARE_TYPES: labels ALL_INTS); an FP variable would both violate it and make the
        // gradcheck's +-eps label perturbation flip the truncated one-hot class (1 -> 0.99999
        // reads back as class 0), which no gradient can match.
        SDVariable labels = sd.var("labels", Nd4j.createFromArray(new int[]{0, 1}));
        List<SDVariable> outs = new SparseSoftmaxCrossEntropyLossWithLogitsBp(sd, logits, labels).outputs();
        SDVariable w1 = sd.var("w1", Nd4j.create(W1_23));
        SDVariable loss = outs.get(0).mul(w1).sum();
        loss.markAsLoss();
        return sd;
    }

    private static SameDiff buildContrastive() {
        SameDiff sd = SameDiff.create();
        SDVariable imageEmbeddings = sd.var("imageEmbeddings", Nd4j.create(P23));
        SDVariable textEmbeddings = sd.var("textEmbeddings", Nd4j.create(new double[][]{{0.5, 0.2, -0.3}, {0.6, -0.4, 0.7}}));
        List<SDVariable> outs = new ContrastiveLossBp(sd, imageEmbeddings, textEmbeddings, 1.0).outputs();
        SDVariable w1 = sd.var("w1", Nd4j.create(W1_23));
        SDVariable w2 = sd.var("w2", Nd4j.create(W3_23));
        SDVariable loss = outs.get(0).mul(w1).sum().add(outs.get(1).mul(w2).sum());
        loss.markAsLoss();
        return sd;
    }

    private static SameDiff buildAttentionDistillationEqualHeads() {
        SameDiff sd = SameDiff.create();
        double[] sVals = {0.4, -0.6, 0.8, -0.3, 0.5, 0.9, 0.2, -0.5};
        double[] tVals = {0.5, 0.2, -0.3, 0.6, -0.4, 0.7, 0.3, 0.1};
        SDVariable studentAttn = sd.var("studentAttn", Nd4j.create(sVals).reshape(1, 2, 2, 2));
        SDVariable teacherAttn = sd.var("teacherAttn", Nd4j.create(tVals).reshape(1, 2, 2, 2));
        List<SDVariable> outs = new AttentionDistillationLossBp(sd, studentAttn, teacherAttn).outputs();
        SDVariable w1 = sd.var("w1", Nd4j.create(new double[]{0.3, 0.2, -0.1, 0.4, -0.2, 0.5, 0.25, -0.15}).reshape(1, 2, 2, 2));
        SDVariable w2 = sd.var("w2", Nd4j.create(new double[]{0.35, 0.45, 0.1, -0.3, 0.6, -0.5, 0.2, 0.15}).reshape(1, 2, 2, 2));
        SDVariable loss = outs.get(0).mul(w1).sum().add(outs.get(1).mul(w2).sum());
        loss.markAsLoss();
        return sd;
    }

    private static SameDiff buildAttentionDistillationGroupedHeads() {
        SameDiff sd = SameDiff.create();
        double[] sVals = {0.4, -0.6, 0.8, -0.3};
        double[] tVals = {0.5, 0.2, -0.3, 0.6, -0.4, 0.7, 0.3, 0.1};
        SDVariable studentAttn = sd.var("studentAttn", Nd4j.create(sVals).reshape(1, 1, 2, 2));
        SDVariable teacherAttn = sd.var("teacherAttn", Nd4j.create(tVals).reshape(1, 2, 2, 2));
        List<SDVariable> outs = new AttentionDistillationLossBp(sd, studentAttn, teacherAttn).outputs();
        SDVariable w1 = sd.var("w1", Nd4j.create(new double[]{0.3, 0.2, -0.1, 0.4}).reshape(1, 1, 2, 2));
        SDVariable w2 = sd.var("w2", Nd4j.create(new double[]{0.35, 0.45, 0.1, -0.3, 0.6, -0.5, 0.2, 0.15}).reshape(1, 2, 2, 2));
        SDVariable loss = outs.get(0).mul(w1).sum().add(outs.get(1).mul(w2).sum());
        loss.markAsLoss();
        return sd;
    }

    private static SameDiff buildDistillationKL() {
        SameDiff sd = SameDiff.create();
        SDVariable studentLogits = sd.var("studentLogits", Nd4j.create(P23));
        SDVariable teacherLogits = sd.var("teacherLogits", Nd4j.create(new double[][]{{0.5, 0.2, -0.3}, {0.6, -0.4, 0.7}}));
        List<SDVariable> outs = new DistillationKLLossBp(sd, studentLogits, teacherLogits, 4.0, 0.5).outputs();
        SDVariable w1 = sd.var("w1", Nd4j.create(W1_23));
        SDVariable w2 = sd.var("w2", Nd4j.create(W3_23));
        SDVariable loss = outs.get(0).mul(w1).sum().add(outs.get(1).mul(w2).sum());
        loss.markAsLoss();
        return sd;
    }

    private static SameDiff buildDistillationKLHardLabels() {
        SameDiff sd = SameDiff.create();
        SDVariable studentLogits = sd.var("studentLogits", Nd4j.create(P23));
        SDVariable teacherLogits = sd.var("teacherLogits", Nd4j.create(new double[][]{{0.5, 0.2, -0.3}, {0.6, -0.4, 0.7}}));
        // Class ids are discrete. Keep the same DOUBLE storage and values, but make them a constant
        // so centered finite differences do not cross the integer truncation boundary between ids.
        SDVariable hardLabels = sd.constant("hardLabels", Nd4j.create(new double[]{0, 2}));
        // alpha=0.3 (<1.0) exercises the hard-label branch (args().length==3 && alpha<1.0), i.e. the
        // rows.rdiv(1.0-alpha) term that the 2-arg case above never reaches.
        List<SDVariable> outs = new DistillationKLLossBp(sd, studentLogits, teacherLogits, hardLabels, 4.0, 0.3).outputs();
        SDVariable w1 = sd.var("w1", Nd4j.create(W1_23));
        SDVariable w2 = sd.var("w2", Nd4j.create(W3_23));
        SDVariable loss = outs.get(0).mul(w1).sum().add(outs.get(1).mul(w2).sum());
        loss.markAsLoss();
        return sd;
    }

    private static SameDiff buildFeatureDistillation() {
        SameDiff sd = SameDiff.create();
        SDVariable studentFeatures = sd.var("studentFeatures", Nd4j.create(P23));
        SDVariable teacherFeatures = sd.var("teacherFeatures", Nd4j.create(new double[][]{{0.5, 0.2, -0.3}, {0.6, -0.4, 0.7}}));
        List<SDVariable> outs = new FeatureDistillationLossBp(sd, studentFeatures, teacherFeatures).outputs();
        SDVariable w1 = sd.var("w1", Nd4j.create(W1_23));
        SDVariable w2 = sd.var("w2", Nd4j.create(W3_23));
        SDVariable loss = outs.get(0).mul(w1).sum().add(outs.get(1).mul(w2).sum());
        loss.markAsLoss();
        return sd;
    }

    private static SameDiff buildFeatureDistillationProjection() {
        SameDiff sd = SameDiff.create();
        SDVariable studentFeatures = sd.var("studentFeatures", Nd4j.create(P23)); // (2,3)
        SDVariable teacherFeatures = sd.var("teacherFeatures", Nd4j.create(new double[][]{{0.5, 0.2}, {0.6, -0.4}})); // (2,2)
        SDVariable projectionWeight = sd.var("projectionWeight",
                Nd4j.create(new double[][]{{0.4, -0.2}, {0.3, 0.5}, {-0.1, 0.25}})); // (3,2)
        List<SDVariable> outs = new FeatureDistillationLossBp(sd, studentFeatures, teacherFeatures, projectionWeight).outputs();
        SDVariable w1 = sd.var("w1", Nd4j.create(W1_23));
        SDVariable w2 = sd.var("w2", Nd4j.create(new double[][]{{0.25, -0.15}, {0.45, 0.1}}));
        SDVariable loss = outs.get(0).mul(w1).sum().add(outs.get(1).mul(w2).sum());
        loss.markAsLoss();
        return sd;
    }

    private static SameDiff buildCtc() {
        SameDiff sd = SameDiff.create();
        // targetLabels is class indices and targetLabelLengths/logitInputLengths are sequence
        // lengths - all three are index inputs per ctc_loss_grad's own contract (native
        // DECLARE_TYPES: ALL_INDICES for inputs 0,2,3; CtcContract.h). An FP variable here would
        // both violate that contract (the native op rejects a DOUBLE input[0]/[2]/[3]) and make no
        // sense to gradcheck - these never receive a cotangent, the same reasoning already applied
        // to SparseSoftmaxCrossEntropyLossWithLogitsBp's integer labels above.
        SDVariable targetLabels = sd.var("targetLabels", Nd4j.createFromArray(new int[]{1, 2}).reshape(1, 2));
        double[] logitVals = new double[16];
        double[] base = {-1.4, -1.6, -1.2, -1.5};
        for (int t = 0; t < 4; t++) {
            for (int k = 0; k < 4; k++) {
                logitVals[t * 4 + k] = base[k] - 0.05 * t + 0.03 * k * t;
            }
        }
        SDVariable logitInputs = sd.var("logitInputs", Nd4j.create(logitVals).reshape(1, 4, 4));
        SDVariable targetLabelLengths = sd.var("targetLabelLengths", Nd4j.createFromArray(new int[]{2}));
        SDVariable logitInputLengths = sd.var("logitInputLengths", Nd4j.createFromArray(new int[]{4}));
        List<SDVariable> outs = new CtcLossBp(sd, targetLabels, logitInputs, targetLabelLengths, logitInputLengths, 0).outputs();
        SDVariable w1 = sd.var("w1", Nd4j.create(new double[]{
                0.3, 0.2, -0.1, 0.4,
                -0.2, 0.5, 0.25, -0.15,
                0.35, 0.45, 0.1, -0.3,
                0.6, -0.5, 0.2, 0.15
        }).reshape(1, 4, 4));
        SDVariable loss = outs.get(0).mul(w1).sum();
        loss.markAsLoss();
        return sd;
    }

    private static SameDiff buildCtcBlankIndexNonZero() {
        SameDiff sd = SameDiff.create();
        // blankIndex=K-1=3: not just "any nonzero" value - it is literally what
        // kernelspec::normalizeCtcBlankIndex (CtcContract.h:104-106) falls back to for any
        // out-of-[0,classes) blankIndex, so this also covers the native default/unset case.
        int blankIndex = 3;
        // Index inputs - see buildCtc() above for the contract/justification.
        SDVariable targetLabels = sd.var("targetLabels", Nd4j.createFromArray(new int[]{0, 1}).reshape(1, 2));
        double[] logitVals = new double[16];
        double[] base = {-1.4, -1.6, -1.2, -1.5};
        for (int t = 0; t < 4; t++) {
            for (int k = 0; k < 4; k++) {
                logitVals[t * 4 + k] = base[k] - 0.05 * t + 0.03 * k * t;
            }
        }
        SDVariable logitInputs = sd.var("logitInputs", Nd4j.create(logitVals).reshape(1, 4, 4));
        SDVariable targetLabelLengths = sd.var("targetLabelLengths", Nd4j.createFromArray(new int[]{2}));
        SDVariable logitInputLengths = sd.var("logitInputLengths", Nd4j.createFromArray(new int[]{4}));
        List<SDVariable> outs = new CtcLossBp(sd, targetLabels, logitInputs, targetLabelLengths, logitInputLengths, blankIndex).outputs();
        SDVariable w1 = sd.var("w1", Nd4j.create(new double[]{
                0.3, 0.2, -0.1, 0.4,
                -0.2, 0.5, 0.25, -0.15,
                0.35, 0.45, 0.1, -0.3,
                0.6, -0.5, 0.2, 0.15
        }).reshape(1, 4, 4));
        SDVariable loss = outs.get(0).mul(w1).sum();
        loss.markAsLoss();
        return sd;
    }

    private static SameDiff buildCtcPerElementLengths() {
        SameDiff sd = SameDiff.create();
        // B=2, static max T=5, L=2: b=0 uses the full extent (frames=5, labels=2, lenSB=5 - tight);
        // b=1 uses a strictly shorter, also-tight extent (frames=3, labels=1, lenSB=3). Different
        // per-element lengths against the same static shape exercise both the time-padding (3<5)
        // and label-padding (1<2) masks together. labels[1][1] is padding beyond lenS_1=1 and is
        // never read by a correct implementation.
        int[] labelVals = {1, 2, 1, 0};
        // Index inputs - see buildCtc() above for the contract/justification.
        SDVariable targetLabels = sd.var("targetLabels", Nd4j.createFromArray(labelVals).reshape(2, 2));
        double[] base = {-1.4, -1.6, -1.2, -1.5};
        double[] logitVals = new double[2 * 5 * 4];
        for (int b = 0; b < 2; b++) {
            for (int t = 0; t < 5; t++) {
                for (int k = 0; k < 4; k++) {
                    logitVals[(b * 5 + t) * 4 + k] = base[k] - 0.05 * t + 0.03 * k * t + 0.07 * b;
                }
            }
        }
        SDVariable logitInputs = sd.var("logitInputs", Nd4j.create(logitVals).reshape(2, 5, 4));
        SDVariable targetLabelLengths = sd.var("targetLabelLengths", Nd4j.createFromArray(new int[]{2, 1}));
        SDVariable logitInputLengths = sd.var("logitInputLengths", Nd4j.createFromArray(new int[]{5, 3}));
        List<SDVariable> outs = new CtcLossBp(sd, targetLabels, logitInputs, targetLabelLengths, logitInputLengths, 0).outputs();
        double[] w1Vals = new double[2 * 5 * 4];
        for (int i = 0; i < w1Vals.length; i++) {
            w1Vals[i] = ((i % 2 == 0) ? 1 : -1) * (0.1 + 0.015 * i);
        }
        SDVariable w1 = sd.var("w1", Nd4j.create(w1Vals).reshape(2, 5, 4));
        SDVariable loss = outs.get(0).mul(w1).sum();
        loss.markAsLoss();
        return sd;
    }

    // ARRAY-input variants below: the bp-op input is the OUTPUT of an upstream op (.add(0.0) on a leaf),
    // not a VARIABLE with a statically-known shape - this is VariableType.ARRAY, whose getShape() is
    // always null, reproducing how a real model's bp-op inputs are routinely the ARRAY outputs of
    // earlier layers rather than leaves with resolvable shapes.

    private static SameDiff buildMeanPairwiseSquaredErrorLossBpArrayInput() {
        SameDiff sd = SameDiff.create();
        SDVariable predictions = sd.var("predictionsLeaf", Nd4j.create(P23)).add(0.0);
        SDVariable labels = sd.var("labels", Nd4j.create(L23));
        SDVariable weights = sd.var("weights", Nd4j.create(WPEREX).reshape(PEREX_SHAPE));
        List<SDVariable> outs = new MeanPairwiseSquaredErrorLossBp(sd, LossReduce.SUM, predictions, weights, labels).outputs();
        SDVariable w1 = sd.var("w1", Nd4j.create(W1_23));
        SDVariable w2 = sd.var("w2", Nd4j.create(W2PEREX).reshape(PEREX_SHAPE));
        SDVariable w3 = sd.var("w3", Nd4j.create(W3_23));
        SDVariable loss = outs.get(0).mul(w1).sum().add(outs.get(1).mul(w2).sum()).add(outs.get(2).mul(w3).sum());
        loss.markAsLoss();
        return sd;
    }

    private static SameDiff buildSoftmaxCrossEntropyLossBpArrayInput() {
        SameDiff sd = SameDiff.create();
        SDVariable predictions = sd.var("predictionsLeaf", Nd4j.create(P23_SM)).add(0.0);
        SDVariable labels = sd.var("labels", Nd4j.create(L23_SM));
        SDVariable weights = sd.var("weights", Nd4j.create(WSCALAR).reshape(SCALAR_SHAPE));
        // labelSmoothing=0.1 (nonzero) so the now-lazy sizeAt(predictions,1) read is actually exercised.
        List<SDVariable> outs = new SoftmaxCrossEntropyLossBp(sd, LossReduce.SUM, predictions, weights, labels, 0.1).outputs();
        SDVariable w1 = sd.var("w1", Nd4j.create(W1_23));
        SDVariable w2 = sd.var("w2", Nd4j.create(W2SCALAR).reshape(SCALAR_SHAPE));
        SDVariable w3 = sd.var("w3", Nd4j.create(W3_23));
        SDVariable loss = outs.get(0).mul(w1).sum().add(outs.get(1).mul(w2).sum()).add(outs.get(2).mul(w3).sum());
        loss.markAsLoss();
        return sd;
    }

    private static SameDiff buildSoftmaxRank3(double[] weightVals, long[] weightShape, double[] w2Vals, LossReduce reduce) {
        SameDiff sd = SameDiff.create();
        SDVariable predictions = sd.var("predictions", Nd4j.create(P234_SM));
        SDVariable labels = sd.var("labels", Nd4j.create(L234_SM));
        SDVariable weights = sd.var("weights", Nd4j.create(weightVals).reshape(weightShape));
        List<SDVariable> outs = new SoftmaxCrossEntropyLossBp(sd, reduce, predictions, weights, labels, 0.1).outputs();
        SDVariable w1 = sd.var("w1", Nd4j.create(W1_234));
        SDVariable w2 = sd.var("w2", Nd4j.create(w2Vals).reshape(weightShape));
        SDVariable w3 = sd.var("w3", Nd4j.create(W3_234));
        SDVariable loss = outs.get(0).mul(w1).sum().add(outs.get(1).mul(w2).sum()).add(outs.get(2).mul(w3).sum());
        loss.markAsLoss();
        return sd;
    }

    private static SameDiff buildSoftmaxArrayWeights(LossReduce reduce) {
        SameDiff sd = SameDiff.create();
        SDVariable predictions = sd.var("predictions", Nd4j.create(P23_SM));
        SDVariable labels = sd.var("labels", Nd4j.create(L23_SM));
        SDVariable weights = sd.var("weightsLeaf", Nd4j.create(WPEREX).reshape(PEREX_SHAPE)).mul(1.0);
        List<SDVariable> outs = new SoftmaxCrossEntropyLossBp(sd, reduce, predictions, weights, labels, 0.1).outputs();
        SDVariable w1 = sd.var("w1", Nd4j.create(W1_23));
        SDVariable w2 = sd.var("w2", Nd4j.create(W2PEREX).reshape(PEREX_SHAPE));
        SDVariable w3 = sd.var("w3", Nd4j.create(W3_23));
        SDVariable loss = outs.get(0).mul(w1).sum().add(outs.get(1).mul(w2).sum()).add(outs.get(2).mul(w3).sum());
        loss.markAsLoss();
        return sd;
    }

    private static SameDiff buildContrastiveArrayInput() {
        SameDiff sd = SameDiff.create();
        SDVariable imageEmbeddings = sd.var("imageEmbeddingsLeaf", Nd4j.create(P23)).add(0.0);
        SDVariable textEmbeddings = sd.var("textEmbeddings", Nd4j.create(new double[][]{{0.5, 0.2, -0.3}, {0.6, -0.4, 0.7}}));
        List<SDVariable> outs = new ContrastiveLossBp(sd, imageEmbeddings, textEmbeddings, 1.0).outputs();
        SDVariable w1 = sd.var("w1", Nd4j.create(W1_23));
        SDVariable w2 = sd.var("w2", Nd4j.create(W3_23));
        SDVariable loss = outs.get(0).mul(w1).sum().add(outs.get(1).mul(w2).sum());
        loss.markAsLoss();
        return sd;
    }

    private static SameDiff buildAttentionDistillationArrayInput() {
        SameDiff sd = SameDiff.create();
        // grouped-heads (sHeads != tHeads, ratio=2) shape so the formula's ratio-dependent terms
        // (previously the "general" branch of the now-eliminated sHeads==tHeads special case) are
        // actually exercised, not just the ratio=1 case.
        double[] sVals = {0.4, -0.6, 0.8, -0.3};
        double[] tVals = {0.5, 0.2, -0.3, 0.6, -0.4, 0.7, 0.3, 0.1};
        SDVariable studentAttn = sd.var("studentAttnLeaf", Nd4j.create(sVals).reshape(1, 1, 2, 2)).add(0.0);
        SDVariable teacherAttn = sd.var("teacherAttnLeaf", Nd4j.create(tVals).reshape(1, 2, 2, 2)).add(0.0);
        List<SDVariable> outs = new AttentionDistillationLossBp(sd, studentAttn, teacherAttn).outputs();
        SDVariable w1 = sd.var("w1", Nd4j.create(new double[]{0.3, 0.2, -0.1, 0.4}).reshape(1, 1, 2, 2));
        SDVariable w2 = sd.var("w2", Nd4j.create(new double[]{0.35, 0.45, 0.1, -0.3, 0.6, -0.5, 0.2, 0.15}).reshape(1, 2, 2, 2));
        SDVariable loss = outs.get(0).mul(w1).sum().add(outs.get(1).mul(w2).sum());
        loss.markAsLoss();
        return sd;
    }

    private static SameDiff buildDistillationKLArrayInput() {
        SameDiff sd = SameDiff.create();
        SDVariable studentLogits = sd.var("studentLogitsLeaf", Nd4j.create(P23)).add(0.0);
        SDVariable teacherLogits = sd.var("teacherLogits", Nd4j.create(new double[][]{{0.5, 0.2, -0.3}, {0.6, -0.4, 0.7}}));
        List<SDVariable> outs = new DistillationKLLossBp(sd, studentLogits, teacherLogits, 4.0, 0.5).outputs();
        SDVariable w1 = sd.var("w1", Nd4j.create(W1_23));
        SDVariable w2 = sd.var("w2", Nd4j.create(W3_23));
        SDVariable loss = outs.get(0).mul(w1).sum().add(outs.get(1).mul(w2).sum());
        loss.markAsLoss();
        return sd;
    }

    private static SameDiff buildFeatureDistillationArrayInput() {
        SameDiff sd = SameDiff.create();
        SDVariable studentFeatures = sd.var("studentFeaturesLeaf", Nd4j.create(P23)).add(0.0);
        SDVariable teacherFeatures = sd.var("teacherFeatures", Nd4j.create(new double[][]{{0.5, 0.2, -0.3}, {0.6, -0.4, 0.7}}));
        List<SDVariable> outs = new FeatureDistillationLossBp(sd, studentFeatures, teacherFeatures).outputs();
        SDVariable w1 = sd.var("w1", Nd4j.create(W1_23));
        SDVariable w2 = sd.var("w2", Nd4j.create(W3_23));
        SDVariable loss = outs.get(0).mul(w1).sum().add(outs.get(1).mul(w2).sum());
        loss.markAsLoss();
        return sd;
    }

    private static SameDiff buildCtcArrayInputLengths() {
        SameDiff sd = SameDiff.create();
        // Index inputs - see buildCtc() above for the contract/justification.
        SDVariable targetLabels = sd.var("targetLabels", Nd4j.createFromArray(new int[]{1, 2}).reshape(1, 2));
        double[] logitVals = new double[16];
        double[] base = {-1.4, -1.6, -1.2, -1.5};
        for (int t = 0; t < 4; t++) {
            for (int k = 0; k < 4; k++) {
                logitVals[t * 4 + k] = base[k] - 0.05 * t + 0.03 * k * t;
            }
        }
        SDVariable logitInputs = sd.var("logitInputs", Nd4j.create(logitVals).reshape(1, 4, 4));
        // lengths fed through a trivial upstream op (VariableType.ARRAY): CtcLossBp.doDiff reads
        // these via graph .get(SDIndex.point(b)) data extraction (never via getShape(), which this
        // input type cannot support), so this exercises the per-element length masking above against
        // an input whose shape metadata is unavailable. A no-op cast (INT32 leaf -> INT64) is the
        // upstream op, rather than .add(0.0): an add's scalar promotes an integer array to the
        // scalar's own (floating) type (Shape.pickPairwiseDataType), which would silently turn these
        // back into FP inputs and defeat the point of this fixture.
        SDVariable targetLabelLengths = sd.var("targetLabelLengthsLeaf", Nd4j.createFromArray(new int[]{2})).castTo(DataType.INT64);
        SDVariable logitInputLengths = sd.var("logitInputLengthsLeaf", Nd4j.createFromArray(new int[]{4})).castTo(DataType.INT64);
        List<SDVariable> outs = new CtcLossBp(sd, targetLabels, logitInputs, targetLabelLengths, logitInputLengths, 0).outputs();
        SDVariable w1 = sd.var("w1", Nd4j.create(new double[]{
                0.3, 0.2, -0.1, 0.4,
                -0.2, 0.5, 0.25, -0.15,
                0.35, 0.45, 0.1, -0.3,
                0.6, -0.5, 0.2, 0.15
        }).reshape(1, 4, 4));
        SDVariable loss = outs.get(0).mul(w1).sum();
        loss.markAsLoss();
        return sd;
    }

    private static SameDiff buildCtcArrayInputLogits() {
        SameDiff sd = SameDiff.create();
        // Index inputs - see buildCtc() above for the contract/justification.
        SDVariable targetLabels = sd.var("targetLabels", Nd4j.createFromArray(new int[]{1, 2}).reshape(1, 2));
        double[] rawVals = new double[16];
        double[] base = {-1.4, -1.6, -1.2, -1.5};
        for (int t = 0; t < 4; t++) {
            for (int k = 0; k < 4; k++) {
                rawVals[t * 4 + k] = base[k] - 0.05 * t + 0.03 * k * t;
            }
        }
        SDVariable rawLogits = sd.var("rawLogits", Nd4j.create(rawVals).reshape(1, 4, 4));
        // logits themselves (not just the lengths) are ARRAY-typed here: CtcLossBp.doDiff must derive
        // every B/T/K/L extent via sizeAt, never getShape()/getArr(), which this input type cannot
        // support, and must not unroll a Java loop sized by any of them.
        SDVariable logitInputs = sd.math().tanh(rawLogits);
        SDVariable targetLabelLengths = sd.var("targetLabelLengths", Nd4j.createFromArray(new int[]{2}));
        SDVariable logitInputLengths = sd.var("logitInputLengths", Nd4j.createFromArray(new int[]{4}));
        List<SDVariable> outs = new CtcLossBp(sd, targetLabels, logitInputs, targetLabelLengths, logitInputLengths, 0).outputs();
        SDVariable w1 = sd.var("w1", Nd4j.create(new double[]{
                0.3, 0.2, -0.1, 0.4,
                -0.2, 0.5, 0.25, -0.15,
                0.35, 0.45, 0.1, -0.3,
                0.6, -0.5, 0.2, 0.15
        }).reshape(1, 4, 4));
        SDVariable loss = outs.get(0).mul(w1).sum();
        loss.markAsLoss();
        return sd;
    }

    private static SameDiff buildCtcDynamicTimePlaceholder() {
        SameDiff sd = SameDiff.create();
        // Index inputs - see buildCtc() above for the contract/justification.
        SDVariable targetLabels = sd.var("targetLabels", Nd4j.createFromArray(new int[]{1, 2}).reshape(1, 2));
        // Declared time extent -1 (unbound): CtcLossBp.doDiff must build the identical graph whether
        // T is known at graph-construction time or not, driving its single time loop from sizeAt
        // rather than the declared shape. associateArrayWithVariable binds a concrete value for
        // execution/gradcheck without resolving the placeholder's declared shape.
        SDVariable logitInputs = sd.placeHolder("logitInputsPh", DataType.DOUBLE, 1, -1, 4);
        double[] logitVals = new double[16];
        double[] base = {-1.4, -1.6, -1.2, -1.5};
        for (int t = 0; t < 4; t++) {
            for (int k = 0; k < 4; k++) {
                logitVals[t * 4 + k] = base[k] - 0.05 * t + 0.03 * k * t;
            }
        }
        sd.associateArrayWithVariable(Nd4j.create(logitVals).reshape(1, 4, 4), logitInputs);
        SDVariable targetLabelLengths = sd.var("targetLabelLengths", Nd4j.createFromArray(new int[]{2}));
        SDVariable logitInputLengths = sd.var("logitInputLengths", Nd4j.createFromArray(new int[]{4}));
        List<SDVariable> outs = new CtcLossBp(sd, targetLabels, logitInputs, targetLabelLengths, logitInputLengths, 0).outputs();
        SDVariable w1 = sd.var("w1", Nd4j.create(new double[]{
                0.3, 0.2, -0.1, 0.4,
                -0.2, 0.5, 0.25, -0.15,
                0.35, 0.45, 0.1, -0.3,
                0.6, -0.5, 0.2, 0.15
        }).reshape(1, 4, 4));
        SDVariable loss = outs.get(0).mul(w1).sum();
        loss.markAsLoss();
        return sd;
    }

    private static SameDiff buildCtcMixedLengthIndexDtypes() {
        // targetLabelLengths (INT64) and logitInputLengths (INT32) deliberately use two different
        // ALL_INDICES dtypes - the native ctc_loss_grad kernel dispatches both length arrays plus
        // targetLabels at one shared index type (ctcWidestIndexType in
        // libnd4j/include/ops/declarable/helpers/ctc.h, used by helpers/{cpu,cuda}/ctcLoss.*): the
        // widest of the three by element size. This exercises that promotion is derived from the
        // actual input dtypes (picking INT64 here) rather than hardcoded to targetLabels' own dtype
        // (which alone is INT32 in this fixture, and would silently truncate logitInputLengths'
        // INT64 values if used as the dispatch type instead).
        SameDiff sd = SameDiff.create();
        SDVariable targetLabels = sd.var("targetLabels", Nd4j.createFromArray(new int[]{1, 2}).reshape(1, 2));
        double[] logitVals = new double[16];
        double[] base = {-1.4, -1.6, -1.2, -1.5};
        for (int t = 0; t < 4; t++) {
            for (int k = 0; k < 4; k++) {
                logitVals[t * 4 + k] = base[k] - 0.05 * t + 0.03 * k * t;
            }
        }
        SDVariable logitInputs = sd.var("logitInputs", Nd4j.create(logitVals).reshape(1, 4, 4));
        SDVariable targetLabelLengths = sd.var("targetLabelLengths", Nd4j.createFromArray(new long[]{2L}));
        SDVariable logitInputLengths = sd.var("logitInputLengths", Nd4j.createFromArray(new int[]{4}));
        List<SDVariable> outs = new CtcLossBp(sd, targetLabels, logitInputs, targetLabelLengths, logitInputLengths, 0).outputs();
        SDVariable w1 = sd.var("w1", Nd4j.create(new double[]{
                0.3, 0.2, -0.1, 0.4,
                -0.2, 0.5, 0.25, -0.15,
                0.35, 0.45, 0.1, -0.3,
                0.6, -0.5, 0.2, 0.15
        }).reshape(1, 4, 4));
        SDVariable loss = outs.get(0).mul(w1).sum();
        loss.markAsLoss();
        return sd;
    }

    // CtcLossBp builds its internal lattice (alpha/beta/prob) in logitInputs.dataType(), not DOUBLE,
    // and its unreachable-position sentinel is that dtype's actual -infinity. GradCheckUtil's
    // numerical differencing only ever runs in DOUBLE (see the forced Nd4j.setDataType above), so it
    // cannot exercise FLOAT/HALF logits; these two tests evaluate CtcLossBp's gradient directly for
    // those dtypes instead of gradchecking it.

    private static INDArray ctcLogitsGradient(DataType dtype, int[] labelVals, double[] logitVals, double[] w1Vals) {
        SameDiff sd = SameDiff.create();
        // Index inputs - see buildCtc() above for the contract/justification.
        SDVariable targetLabels = sd.var("targetLabels", Nd4j.createFromArray(labelVals).reshape(1, 2));
        SDVariable logitInputs = sd.var("logitInputs", Nd4j.create(logitVals, new long[]{1, 4, 4}, dtype));
        SDVariable targetLabelLengths = sd.var("targetLabelLengths", Nd4j.createFromArray(new int[]{2}));
        SDVariable logitInputLengths = sd.var("logitInputLengths", Nd4j.createFromArray(new int[]{4}));
        List<SDVariable> outs = new CtcLossBp(sd, targetLabels, logitInputs, targetLabelLengths, logitInputLengths, 0).outputs();
        SDVariable w1 = sd.var("w1", Nd4j.create(w1Vals, new long[]{1, 4, 4}, dtype));
        SDVariable loss = outs.get(0).mul(w1).sum();
        loss.markAsLoss();
        Map<String, INDArray> grads = sd.calculateGradients(Collections.emptyMap(), "logitInputs");
        return grads.get("logitInputs");
    }

    @Test
    public void testCtcLossBpFloatMatchesDouble() {
        int[] labelVals = {1, 2};
        double[] base = {-1.4, -1.6, -1.2, -1.5};
        double[] logitVals = new double[16];
        for (int t = 0; t < 4; t++) {
            for (int k = 0; k < 4; k++) {
                logitVals[t * 4 + k] = base[k] - 0.05 * t + 0.03 * k * t;
            }
        }
        double[] w1Vals = {
                0.3, 0.2, -0.1, 0.4,
                -0.2, 0.5, 0.25, -0.15,
                0.35, 0.45, 0.1, -0.3,
                0.6, -0.5, 0.2, 0.15
        };

        INDArray gradDouble = ctcLogitsGradient(DataType.DOUBLE, labelVals, logitVals, w1Vals);
        INDArray gradFloat = ctcLogitsGradient(DataType.FLOAT, labelVals, logitVals, w1Vals);

        assertTrue(gradFloat.dataType() == DataType.FLOAT, "expected a FLOAT gradient, got " + gradFloat.dataType());
        for (int i = 0; i < gradFloat.length(); i++) {
            assertTrue(Double.isFinite(gradFloat.getDouble(i)), "non-finite FLOAT CtcLossBp gradient at flat index " + i);
        }
        for (int i = 0; i < gradFloat.length(); i++) {
            double vf = gradFloat.getDouble(i);
            double vd = gradDouble.getDouble(i);
            double tol = 1e-2 * Math.max(1.0, Math.abs(vd));
            assertTrue(Math.abs(vf - vd) <= tol,
                    "FLOAT/DOUBLE CtcLossBp gradient mismatch at flat index " + i + ": float=" + vf + " double=" + vd);
        }
    }

    @Test
    public void testCtcLossBpHalfFiniteGradient() {
        // b=0: repeated label [1,1] (an adjacent repeat, forcing the skip mask's negInf branch) at
        // the full extent (frames=5, labels=2); b=1: a strictly shorter extent (frames=3, labels=1),
        // i.e. padded frames and labels relative to the static T=5,L=2 shape - unreachable lattice
        // positions on both axes together, in HALF.
        int[] labelVals = {1, 1, 1, 0};
        double[] base = {-1.4, -1.6, -1.2, -1.5};
        double[] logitVals = new double[2 * 5 * 4];
        for (int b = 0; b < 2; b++) {
            for (int t = 0; t < 5; t++) {
                for (int k = 0; k < 4; k++) {
                    logitVals[(b * 5 + t) * 4 + k] = base[k] - 0.05 * t + 0.03 * k * t + 0.07 * b;
                }
            }
        }
        double[] w1Vals = new double[2 * 5 * 4];
        for (int i = 0; i < w1Vals.length; i++) {
            w1Vals[i] = ((i % 2 == 0) ? 1 : -1) * (0.1 + 0.015 * i);
        }

        SameDiff sd = SameDiff.create();
        // Index inputs - see buildCtc() above for the contract/justification.
        SDVariable targetLabels = sd.var("targetLabels", Nd4j.createFromArray(labelVals).reshape(2, 2));
        SDVariable logitInputs = sd.var("logitInputs", Nd4j.create(logitVals, new long[]{2, 5, 4}, DataType.HALF));
        SDVariable targetLabelLengths = sd.var("targetLabelLengths", Nd4j.createFromArray(new int[]{2, 1}));
        SDVariable logitInputLengths = sd.var("logitInputLengths", Nd4j.createFromArray(new int[]{5, 3}));
        List<SDVariable> outs = new CtcLossBp(sd, targetLabels, logitInputs, targetLabelLengths, logitInputLengths, 0).outputs();
        SDVariable w1 = sd.var("w1", Nd4j.create(w1Vals, new long[]{2, 5, 4}, DataType.HALF));
        SDVariable loss = outs.get(0).mul(w1).sum();
        loss.markAsLoss();

        INDArray grad = sd.calculateGradients(Collections.emptyMap(), "logitInputs").get("logitInputs");
        assertTrue(grad.dataType() == DataType.HALF, "expected a HALF gradient, got " + grad.dataType());
        for (int i = 0; i < grad.length(); i++) {
            assertTrue(Double.isFinite(grad.getDouble(i)), "non-finite HALF CtcLossBp gradient at flat index " + i);
        }
    }
}
