/*
 *  ******************************************************************************
 *  *
 *  * Licensed under the Apache License, Version 2.0 (the "License");
 *  * you may not use this file except in compliance with the License.
 *  * You may obtain a copy of the License at
 *  *
 *  *     http://www.apache.org/licenses/LICENSE-2.0
 *  *
 *  * Unless required by applicable law or agreed to in writing, software
 *  * distributed under the License is distributed on an "AS IS" BASIS,
 *  * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 *  * See the License for the specific language governing permissions and
 *  * limitations under the License.
 *  * SPDX-License-Identifier: Apache-2.0
 *  *****************************************************************************
 */

package org.eclipse.deeplearning4j.frameworks.samediff;

import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.BeforeEach;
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
import org.nd4j.linalg.api.ops.impl.loss.DistillationKLLoss;
import org.nd4j.linalg.api.ops.impl.loss.bp.CtcLossBp;
import org.nd4j.linalg.api.ops.impl.loss.bp.DistillationKLLossBp;
import org.nd4j.linalg.api.ops.impl.loss.bp.MeanPairwiseSquaredErrorLossBp;
import org.nd4j.linalg.api.ops.impl.loss.bp.MeanSquaredErrorLossBp;
import org.nd4j.linalg.api.ops.impl.loss.bp.SoftmaxCrossEntropyLossBp;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.factory.Nd4jBackend;
import org.nd4j.linalg.indexing.NDArrayIndex;

import java.util.Arrays;
import java.util.Collections;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Independent finite-difference coverage for the shared LossReduce second-order path, plus
 * regressions for the Distillation KL teacher-probability contraction and CTC dynamic frame gather.
 */
public class LossGradientContractRegressionTest extends BaseNd4jTestWithBackends {

    private static final long[][] SHAPES = {{2, 3}, {2, 2, 3}};
    private static final LossReduce[] ALL_REDUCTIONS = {
            LossReduce.NONE,
            LossReduce.SUM,
            LossReduce.MEAN_BY_WEIGHT,
            LossReduce.MEAN_BY_NONZERO_WEIGHT_COUNT
    };
    private static final LossReduce[] WEIGHTED_MEANS = {
            LossReduce.MEAN_BY_WEIGHT,
            LossReduce.MEAN_BY_NONZERO_WEIGHT_COUNT
    };

    private DataType initialDataType;

    @BeforeEach
    public void before() {
        initialDataType = Nd4j.dataType();
        Nd4j.setDataType(DataType.DOUBLE);
    }

    @AfterEach
    public void after() {
        Nd4j.setDataType(initialDataType);
    }

    @ParameterizedTest(name = "{1}")
    @MethodSource("positiveWeightCases")
    public void testWeightedMseSecondOrderContinuousBranch(Nd4jBackend backend, String caseName, long[] shape,
                                                           LossReduce reduction, boolean scalarWeights) {
        SameDiff sd = buildMseGraph(shape, reduction, scalarWeights, false);
        assertTrue(GradCheckUtil.checkGradients(sd, null), "Second-order gradient check failed for " + caseName);
    }

    @ParameterizedTest(name = "{1}")
    @MethodSource("zeroDenominatorCases")
    public void testWeightedMseZeroDenominatorBranch(Nd4jBackend backend, String caseName, long[] shape,
                                                      LossReduce reduction, boolean scalarWeights) {
        SameDiff sd = buildMseGraph(shape, reduction, scalarWeights, true);
        Map<String, INDArray> gradients = sd.calculateGradients(null,
                Arrays.asList("predictions", "weights", "labels"));

        // DivideNoNan defines this nondifferentiable denominator-zero branch as zero. Do not run
        // finite differences at this point: a perturbation leaves the branch and the derivative is
        // undefined there. Positive-weight cases above verify the continuous label/weight paths.
        assertZeroGradient(gradients, "predictions", caseName);
        assertZeroGradient(gradients, "weights", caseName);
        assertZeroGradient(gradients, "labels", caseName);
    }

    @ParameterizedTest(name = "{1}")
    @MethodSource("distillationCases")
    public void testDistillationKLLossBpSecondOrder(Nd4jBackend backend, String caseName, long[] shape,
                                                    boolean hardLabels, boolean arrayInputs, String seedMode) {
        SameDiff sd = buildDistillationGraph(shape, hardLabels, arrayInputs, seedMode);
        assertTrue(GradCheckUtil.checkGradients(sd, null), "Second-order gradient check failed for " + caseName);
    }

    @ParameterizedTest(name = "CtcLossBp_dynamicFrameGather_{0}")
    @MethodSource("ctcCases")
    public void testCtcLossBpDynamicFrameGather(Nd4jBackend backend) {
        SameDiff sd = SameDiff.create();
        SDVariable labels = sd.var("labels", Nd4j.createFromArray(new int[]{1, 2}).reshape(1, 2));
        SDVariable logits = sd.var("logits", Nd4j.create(sequence(16, -1.3, 0.037)).reshape(1, 4, 4));
        SDVariable labelLengths = sd.var("labelLengths", Nd4j.createFromArray(new int[]{2}));
        SDVariable inputLengths = sd.var("inputLengths", Nd4j.createFromArray(new int[]{4}));
        List<SDVariable> outputs = new CtcLossBp(sd, labels, logits, labelLengths, inputLengths, 0).outputs();
        SDVariable upstream = sd.var("upstream", Nd4j.create(sequence(16, -0.25, 0.031)).reshape(1, 4, 4));
        outputs.get(0).mul(upstream).sum().markAsLoss();

        assertTrue(GradCheckUtil.checkGradients(sd, null),
                "Second-order CTC gradient check failed for dynamic scalar frame gathers");
    }

    @ParameterizedTest(name = "{1}")
    @MethodSource("softmaxCrossEntropyWeightCases")
    public void testSoftmaxCrossEntropyWeightBroadcastContract(Nd4jBackend backend, String caseName,
                                                                String weightForm, LossReduce reduction) {
        SameDiff sd = SameDiff.create();
        INDArray logitsValues = Nd4j.create(sequence(12, -0.8, 0.137)).reshape(3, 4);
        INDArray labelsValues = Nd4j.create(sequence(12, 0.1, 0.061)).reshape(3, 4);
        SDVariable logits = sd.var("logits", logitsValues);
        SDVariable labels = sd.var("labels", labelsValues);
        INDArray weightValues = softmaxWeights(weightForm);
        if ("STRIDED_ROW_RANK_TWO".equals(weightForm)) {
            assertTrue(weightValues.stride(1) != 1, "Expected a non-contiguous weight view for " + caseName);
        }
        SDVariable weights = sd.var("weights", weightValues);
        List<SDVariable> outputs = new SoftmaxCrossEntropyLossBp(sd, reduction, logits, weights, labels, 0.0).outputs();
        // An op output carries a data type before execution but no static shape
        // (SDVariable.getShape() is null for ARRAY variables); the weight gradient's shape is
        // asserted on the executed array below.
        assertEquals(DataType.DOUBLE, outputs.get(1).dataType(),
                "Weight-gradient metadata must preserve floating output dtype for " + caseName);

        SDVariable upstreamLogits = sd.var("upstreamLogits",
                Nd4j.create(sequence(12, 0.21, -0.029)).reshape(3, 4));
        SDVariable upstreamWeights = sd.var("upstreamWeights",
                Nd4j.create(sequence(Math.toIntExact(weightValues.length()), -0.17, 0.083)).reshape(weightValues.shape()));
        SDVariable upstreamLabels = sd.var("upstreamLabels",
                Nd4j.create(sequence(12, -0.31, 0.047)).reshape(3, 4));
        outputs.get(0).mul(upstreamLogits).sum()
                .add(outputs.get(1).mul(upstreamWeights).sum())
                .add(outputs.get(2).mul(upstreamLabels).sum()).markAsLoss();

        INDArray weightGradient = sd.outputSingle(null, outputs.get(1).name());
        assertArrayEquals(weightValues.shape(), weightGradient.shape(),
                "Runtime weight-gradient shape must match the original weights for " + caseName);
        assertEquals(DataType.DOUBLE, weightGradient.dataType(),
                "Runtime weight-gradient dtype must remain DOUBLE for " + caseName);
        assertTrue(GradCheckUtil.checkGradients(sd, null),
                "Softmax cross-entropy weight broadcast gradient check failed for " + caseName);
        if (weightValues.length() == 1) {
            double expectedForward = scalarWeightCrossEntropyReference(logitsValues, labelsValues,
                    weightValues.getDouble(0), reduction);
            double actualForward = Nd4j.loss().softmaxCrossEntropy(labelsValues, logitsValues, weightValues,
                    reduction, 0.0).getDouble(0);
            assertEquals(expectedForward, actualForward, 1e-10,
                    "Forward scalar-weight denominator must count each broadcast copy for " + caseName);
        }
    }

    /**
     * The unreduced loss takes every weight form the reduced modes and the gradient take: each
     * example's loss is its unweighted loss times that example's weight.
     */
    @ParameterizedTest(name = "{1}")
    @MethodSource("softmaxCrossEntropyUnreducedWeightCases")
    public void testSoftmaxCrossEntropyUnreducedLossAcceptsEveryWeightForm(Nd4jBackend backend, String caseName,
                                                                           String weightForm) {
        INDArray logits = Nd4j.create(sequence(12, -0.8, 0.137)).reshape(3, 4);
        INDArray labels = Nd4j.create(sequence(12, 0.1, 0.061)).reshape(3, 4);
        INDArray weights = softmaxWeights(weightForm);
        double[] unweighted = Nd4j.loss().softmaxCrossEntropy(labels, logits, Nd4j.scalar(1.0), LossReduce.NONE, 0.0)
                .reshape(3).toDoubleVector();
        double[] expected = new double[3];
        for (int example = 0; example < 3; example++) {
            expected[example] = unweighted[example] * weights.getDouble(weights.length() == 1 ? 0 : example);
        }

        INDArray actual = Nd4j.loss().softmaxCrossEntropy(labels, logits, weights, LossReduce.NONE, 0.0);
        assertEquals(3, actual.length(), "Unreduced loss must hold one value per example for " + caseName);
        assertArrayEquals(expected, actual.reshape(3).toDoubleVector(), 1e-12,
                "Unreduced loss differs from loss times example weight for " + caseName);
    }

    @ParameterizedTest(name = "{1}")
    @MethodSource("softmaxCrossEntropySecondOrderCases")
    public void testSoftmaxCrossEntropySecondOrderVjp(Nd4jBackend backend, String caseName,
                                                       LossReduce reduction, double labelSmoothing,
                                                       String weightForm, boolean arrayInput, long[] shape) {
        int length = elementCount(shape);
        SameDiff sd = SameDiff.create();
        SDVariable logits = sd.var("logits", Nd4j.create(sequence(length, -0.63, 0.217)).reshape(shape));
        if (arrayInput) {
            logits = logits.add(0.0);
        }
        SDVariable labels = sd.var("labels", Nd4j.create(sequence(length, 0.17, 0.113)).reshape(shape));
        INDArray weightValues = softmaxWeights(weightForm);
        SDVariable weights = sd.var("weights", weightValues);
        List<SDVariable> outputs = new SoftmaxCrossEntropyLossBp(sd, reduction, logits, weights, labels,
                labelSmoothing).outputs();
        SDVariable upstreamLogits = sd.var("upstreamLogits",
                Nd4j.create(sequence(length, -0.29, 0.071)).reshape(shape));
        SDVariable upstreamWeights = sd.var("upstreamWeights",
                Nd4j.create(sequence(Math.toIntExact(weightValues.length()), 0.31, -0.047))
                        .reshape(weightValues.shape()));
        SDVariable upstreamLabels = sd.var("upstreamLabels",
                Nd4j.create(sequence(length, 0.23, -0.059)).reshape(shape));
        outputs.get(0).mul(upstreamLogits).sum()
                .add(outputs.get(1).mul(upstreamWeights).sum())
                .add(outputs.get(2).mul(upstreamLabels).sum()).markAsLoss();

        assertTrue(GradCheckUtil.checkGradients(sd, null),
                "Softmax cross-entropy second-order VJP failed for " + caseName);
    }

    /**
     * A weights array holding one element is one weight shared by every loss, whatever its rank.
     * The loss and its gradients must equal those of the same weight passed as a rank-0 scalar,
     * and the weight gradient keeps the shape the weights were passed in.
     */
    @ParameterizedTest(name = "{1}")
    @MethodSource("oneElementWeightCases")
    public void testOneElementWeightsOfAnyRankActAsScalarWeight(Nd4jBackend backend, String caseName, String family,
                                                                LossReduce reduction, long[] weightShape) {
        Map<String, INDArray> expected = lossValueAndGradients(family, reduction, Nd4j.scalar(0.7));
        Map<String, INDArray> actual = lossValueAndGradients(family, reduction,
                Nd4j.create(new double[]{0.7}).reshape(weightShape));

        assertTrue(expected.get("loss").equalsWithEps(actual.get("loss"), 1e-12),
                "Loss differs from the rank-0 weight for " + caseName + ": expected " + expected.get("loss")
                        + " but was " + actual.get("loss"));
        assertTrue(expected.get("predictions").equalsWithEps(actual.get("predictions"), 1e-12),
                "Prediction gradient differs from the rank-0 weight for " + caseName + ": expected "
                        + expected.get("predictions") + " but was " + actual.get("predictions"));
        assertArrayEquals(weightShape, actual.get("weights").shape(),
                "Weight gradient must keep the shape of the weights for " + caseName);
        assertEquals(expected.get("weights").getDouble(0), actual.get("weights").getDouble(0), 1e-12,
                "Weight gradient differs from the rank-0 weight for " + caseName);
    }

    /**
     * The weights multiply losses held in the floating type of the predictions. Weights stored in
     * another type (wider, or integer) are widened to it: the loss and the prediction gradient
     * equal those of the same weights stored in the predictions' type.
     */
    @ParameterizedTest(name = "{1}")
    @MethodSource("weightDataTypeCases")
    public void testWeightsOfAnotherDataTypeAreWidenedToTheLossType(Nd4jBackend backend, String caseName,
                                                                    String family, LossReduce reduction,
                                                                    DataType weightType) {
        // One weight per example, at the rank of the per-example loss each op requires.
        long[] weightShape = "softmaxCrossEntropy".equals(family) ? new long[]{2, 1} : new long[]{2, 1, 1};
        INDArray weightValues = Nd4j.create(new double[]{1.0, 2.0}).reshape(weightShape);
        Map<String, INDArray> expected = lossValueAndGradients(family, reduction,
                weightValues.castTo(DataType.FLOAT), DataType.FLOAT, false);
        Map<String, INDArray> actual = lossValueAndGradients(family, reduction,
                weightValues.castTo(weightType), DataType.FLOAT, false);

        assertEquals(DataType.FLOAT, actual.get("loss").dataType(),
                "Loss must stay in the predictions' floating type for " + caseName);
        assertTrue(expected.get("loss").equalsWithEps(actual.get("loss"), 1e-5),
                "Loss differs from FLOAT weights for " + caseName + ": expected " + expected.get("loss")
                        + " but was " + actual.get("loss"));
        assertTrue(expected.get("predictions").equalsWithEps(actual.get("predictions"), 1e-5),
                "Prediction gradient differs from FLOAT weights for " + caseName + ": expected "
                        + expected.get("predictions") + " but was " + actual.get("predictions"));
    }

    /**
     * mean_pairwssqerr_loss forms its pairs inside one example over every element of it, whatever
     * the rank: for [batch, d0, ..., dN] data the loss of one example is the mean, over the
     * unordered pairs i &lt; j of its d0*...*dN elements, of ((p_i - p_j) - (l_i - l_j))^2.
     */
    @ParameterizedTest(name = "{1}")
    @MethodSource("pairwiseShapeCases")
    public void testMeanPairwiseSquaredErrorPairsSpanTheExample(Nd4jBackend backend, String caseName, long[] shape) {
        int length = elementCount(shape);
        int batch = Math.toIntExact(shape[0]);
        int perExample = length / batch;
        double[] predictionValues = sequence(length, -0.35, 0.083);
        double[] labelValues = new double[length];
        for (int i = 0; i < length; i++) {
            labelValues[i] = 0.11 * ((i * i) % 7) - 0.2;
        }
        double[] expected = new double[batch];
        double expectedSum = 0.0;
        for (int b = 0; b < batch; b++) {
            double pairSum = 0.0;
            for (int i = 0; i < perExample; i++) {
                for (int j = i + 1; j < perExample; j++) {
                    double di = predictionValues[b * perExample + i] - labelValues[b * perExample + i];
                    double dj = predictionValues[b * perExample + j] - labelValues[b * perExample + j];
                    pairSum += (di - dj) * (di - dj);
                }
            }
            expected[b] = pairSum / (perExample * (perExample - 1) / 2.0);
            expectedSum += expected[b];
        }
        long[] perExampleShape = new long[shape.length];
        Arrays.fill(perExampleShape, 1L);
        perExampleShape[0] = batch;

        INDArray predictions = Nd4j.create(predictionValues).reshape(shape);
        INDArray labels = Nd4j.create(labelValues).reshape(shape);
        INDArray weights = Nd4j.scalar(1.0);
        INDArray unreduced = Nd4j.loss().meanPairwiseSquaredError(labels, predictions, weights, LossReduce.NONE);
        assertArrayEquals(perExampleShape, unreduced.shape(),
                "Unreduced loss must hold one value per example for " + caseName);
        assertArrayEquals(expected, unreduced.reshape(batch).toDoubleVector(), 1e-12,
                "Per-example loss differs from the mean over the example's pairs for " + caseName);
        assertEquals(expectedSum,
                Nd4j.loss().meanPairwiseSquaredError(labels, predictions, weights, LossReduce.SUM).getDouble(0),
                1e-12, "Summed loss differs from the mean over each example's pairs for " + caseName);

        SameDiff firstOrder = SameDiff.create();
        firstOrder.loss().meanPairwiseSquaredError("loss", firstOrder.var("labels", labels),
                firstOrder.var("predictions", predictions),
                firstOrder.var("weights", Nd4j.create(new double[]{0.45, 1.2}).reshape(perExampleShape)),
                LossReduce.MEAN_BY_WEIGHT);
        assertTrue(GradCheckUtil.checkGradients(firstOrder, null),
                "Mean pairwise squared error gradient check failed for " + caseName);

        SameDiff secondOrder = SameDiff.create();
        List<SDVariable> outputs = new MeanPairwiseSquaredErrorLossBp(secondOrder, LossReduce.MEAN_BY_WEIGHT,
                secondOrder.var("predictions", predictions),
                secondOrder.var("weights", Nd4j.create(new double[]{0.45, 1.2}).reshape(perExampleShape)),
                secondOrder.var("labels", labels)).outputs();
        SDVariable upstreamPredictions = secondOrder.var("upstreamPredictions",
                Nd4j.create(sequence(length, 0.2, -0.019)).reshape(shape));
        SDVariable upstreamWeights = secondOrder.var("upstreamWeights",
                Nd4j.create(new double[]{-0.3, 0.17}).reshape(perExampleShape));
        SDVariable upstreamLabels = secondOrder.var("upstreamLabels",
                Nd4j.create(sequence(length, -0.15, 0.023)).reshape(shape));
        outputs.get(0).mul(upstreamPredictions).sum()
                .add(outputs.get(1).mul(upstreamWeights).sum())
                .add(outputs.get(2).mul(upstreamLabels).sum()).markAsLoss();
        assertTrue(GradCheckUtil.checkGradients(secondOrder, null),
                "Mean pairwise squared error second-order gradient check failed for " + caseName);
    }

    /**
     * An example of one element ([batch, 1, ..., 1] data, or rank-1 data, which has no example
     * axis) has no pair: its mean pairwise loss is 0 and so is every derivative (TF's div_no_nan).
     * The pair scale 2/(n(n-1)) is +inf at n = 1 and turned the loss and the gradients into NaN.
     */
    @ParameterizedTest(name = "{1}")
    @MethodSource("pairwiseOneElementCases")
    public void testMeanPairwiseSquaredErrorOneElementExampleHasNoPairs(Nd4jBackend backend, String caseName,
                                                                         long[] shape, LossReduce reduction) {
        int length = elementCount(shape);
        INDArray predictionValues = Nd4j.create(sequence(length, -0.35, 0.29)).reshape(shape);
        INDArray labelValues = Nd4j.create(sequence(length, 0.4, -0.13)).reshape(shape);

        SameDiff sd = SameDiff.create();
        SDVariable predictions = sd.var("predictions", predictionValues);
        SDVariable labels = sd.var("labels", labelValues);
        SDVariable weights = sd.var("weights", Nd4j.scalar(0.7));
        SDVariable loss = sd.loss().meanPairwiseSquaredError("loss", labels, predictions, weights, reduction);
        INDArray lossValue = sd.outputSingle(null, loss.name());
        assertArrayEquals(new double[Math.toIntExact(lossValue.length())], lossValue.toDoubleVector(), 0.0,
                "Loss of one-element examples must be 0 for " + caseName + ", was " + lossValue);
        Map<String, INDArray> gradients = sd.calculateGradients(null,
                Arrays.asList("predictions", "labels", "weights"));
        for (String variable : new String[]{"predictions", "labels", "weights"}) {
            INDArray gradient = gradients.get(variable);
            assertNotNull(gradient, "Missing gradient for " + variable + " in " + caseName);
            assertArrayEquals(new double[Math.toIntExact(gradient.length())], gradient.toDoubleVector(), 0.0,
                    "Gradient of " + variable + " must be 0 for one-element examples in " + caseName
                            + ", was " + gradient);
        }

        if (shape.length < 2) {
            return;
        }
        SameDiff secondOrder = SameDiff.create();
        List<SDVariable> outputs = new MeanPairwiseSquaredErrorLossBp(secondOrder, reduction,
                secondOrder.var("predictions", predictionValues),
                secondOrder.var("weights", Nd4j.scalar(0.7)),
                secondOrder.var("labels", labelValues)).outputs();
        outputs.get(0).mul(secondOrder.var("upstreamPredictions",
                        Nd4j.create(sequence(length, 0.2, -0.019)).reshape(shape))).sum()
                .add(outputs.get(1).mul(secondOrder.var("upstreamWeights", Nd4j.scalar(-0.3))).sum())
                .add(outputs.get(2).mul(secondOrder.var("upstreamLabels",
                        Nd4j.create(sequence(length, -0.15, 0.023)).reshape(shape))).sum()).markAsLoss();
        Map<String, INDArray> secondOrderGradients = secondOrder.calculateGradients(null,
                Arrays.asList("predictions", "weights", "labels"));
        for (Map.Entry<String, INDArray> entry : secondOrderGradients.entrySet()) {
            INDArray gradient = entry.getValue();
            assertArrayEquals(new double[Math.toIntExact(gradient.length())], gradient.toDoubleVector(), 0.0,
                    "Second-order gradient of " + entry.getKey() + " must be 0 for one-element examples in "
                            + caseName + ", was " + gradient);
        }
    }

    @ParameterizedTest
    @MethodSource("hardLabelBackends")
    public void testFloatingDistillationHardLabelAdjointIsZero(Nd4jBackend backend) {
        SameDiff sd = SameDiff.create();
        SDVariable student = sd.var("student", Nd4j.create(new double[][]{{-0.7, 0.2, 1.1}, {0.5, -1.0, 0.3}}));
        SDVariable teacher = sd.var("teacher", Nd4j.create(new double[][]{{0.4, -0.6, 0.8}, {-0.2, 0.9, -0.5}}));
        INDArray hardLabelValues = Nd4j.create(new double[]{0.0, 2.0});
        SDVariable hardLabels = sd.var("hardLabels", hardLabelValues);
        assertEquals(DataType.DOUBLE, hardLabelValues.dataType(), "Floating class-index storage must remain DOUBLE");
        assertArrayEquals(new double[]{0.0, 2.0}, hardLabelValues.toDoubleVector(), 0.0,
                "Hard-label class ids must be preserved exactly");

        DistillationKLLoss lossOp = new DistillationKLLoss(sd, student, teacher, hardLabels, 2.5, 0.35);
        SDVariable loss = lossOp.outputVariable();
        List<SDVariable> derivatives = lossOp.doDiff(Collections.singletonList(sd.onesLike(loss)));
        assertArrayEquals(new double[]{0.0, 0.0}, derivatives.get(2).eval().toDoubleVector(), 0.0,
                "Class-index labels have zero doDiff adjoint in the native hard-label contract");
    }

    private static Stream<Arguments> positiveWeightCases() {
        return BACKENDS.stream().flatMap(backend -> Arrays.stream(SHAPES).flatMap(shape ->
                Stream.of(Boolean.TRUE, Boolean.FALSE).flatMap(scalarWeights ->
                        Arrays.stream(ALL_REDUCTIONS).map(reduction -> Arguments.of(backend,
                                mseCaseName(shape, reduction, scalarWeights), shape, reduction, scalarWeights)))));
    }

    private static Stream<Arguments> zeroDenominatorCases() {
        return BACKENDS.stream().flatMap(backend -> Arrays.stream(SHAPES).flatMap(shape ->
                Stream.of(Boolean.TRUE, Boolean.FALSE).flatMap(scalarWeights ->
                        Arrays.stream(WEIGHTED_MEANS).map(reduction -> Arguments.of(backend,
                                "MSE_zeroDenominator_" + reduction + "_" + weightName(scalarWeights)
                                        + "_" + Arrays.toString(shape),
                                shape, reduction, scalarWeights)))));
    }

    private static Stream<Arguments> softmaxCrossEntropySecondOrderCases() {
        return BACKENDS.stream().flatMap(backend -> Stream.of(
                Arguments.of(backend, "SoftmaxCrossEntropy_meanByWeight_smoothed_columnWeights",
                        LossReduce.MEAN_BY_WEIGHT, 0.1, "COLUMN_RANK_TWO", false, new long[]{3, 3}),
                Arguments.of(backend, "SoftmaxCrossEntropy_meanByNonzero_scalarWeights",
                        LossReduce.MEAN_BY_NONZERO_WEIGHT_COUNT, 0.0, "SCALAR", false, new long[]{3, 3}),
                Arguments.of(backend, "SoftmaxCrossEntropy_arrayInput_smoothed_sum",
                        LossReduce.SUM, 0.1, "SCALAR", true, new long[]{3, 3}),
                // Rank-1 logits make the per-example loss a rank-0 scalar; with an op-output
                // (shape unknown at graph build) the weights reach it through runtime shape ops.
                Arguments.of(backend, "SoftmaxCrossEntropy_rankOne_arrayInput_scalar0D_sum",
                        LossReduce.SUM, 0.0, "SCALAR_0D", true, new long[]{3}),
                Arguments.of(backend, "SoftmaxCrossEntropy_rankOne_variableInput_scalar0D_sum",
                        LossReduce.SUM, 0.0, "SCALAR_0D", false, new long[]{3})));
    }

    private static Stream<Arguments> softmaxCrossEntropyUnreducedWeightCases() {
        String[] weightForms = {"SCALAR", "SCALAR_0D", "SCALAR_RANK_ONE", "SCALAR_OFFSET_VIEW", "RANK_ONE",
                "ROW_RANK_TWO", "COLUMN_RANK_TWO", "STRIDED_ROW_RANK_TWO"};
        return BACKENDS.stream().flatMap(backend -> Arrays.stream(weightForms).map(weightForm ->
                Arguments.of(backend, "SoftmaxCrossEntropy_unreduced_" + weightForm, weightForm)));
    }

    private static Stream<Arguments> pairwiseShapeCases() {
        long[][] shapes = {{2, 3}, {2, 2, 3}, {2, 2, 2, 2}};
        return BACKENDS.stream().flatMap(backend -> Arrays.stream(shapes).map(shape -> Arguments.of(backend,
                "MeanPairwiseSquaredError_pairsSpanTheExample_" + Arrays.toString(shape), shape)));
    }

    private static Stream<Arguments> pairwiseOneElementCases() {
        long[][] shapes = {{3, 1}, {2, 1, 1}, {3}};
        return BACKENDS.stream().flatMap(backend -> Arrays.stream(shapes).flatMap(shape ->
                Arrays.stream(ALL_REDUCTIONS).map(reduction -> Arguments.of(backend,
                        "MeanPairwiseSquaredError_oneElementExample_" + reduction + "_" + Arrays.toString(shape),
                        shape, reduction))));
    }

    private static Stream<Arguments> oneElementWeightCases() {
        String[] families = {"absoluteDifference", "cosineDistance", "hingeLoss", "huberLoss", "logLoss",
                "logPoisson", "meanPairwiseSquaredError", "meanSquaredError", "sigmoidCrossEntropy",
                "softmaxCrossEntropy"};
        long[][] weightShapes = {{1}, {1, 1}};
        return BACKENDS.stream().flatMap(backend -> Arrays.stream(families).flatMap(family ->
                Arrays.stream(ALL_REDUCTIONS).flatMap(reduction ->
                        Arrays.stream(weightShapes).map(weightShape -> Arguments.of(backend,
                                family + "_" + reduction + "_weights" + Arrays.toString(weightShape),
                                family, reduction, weightShape)))));
    }

    private static Stream<Arguments> weightDataTypeCases() {
        String[] families = {"absoluteDifference", "cosineDistance", "hingeLoss", "huberLoss", "logLoss",
                "logPoisson", "meanPairwiseSquaredError", "meanSquaredError", "sigmoidCrossEntropy",
                "softmaxCrossEntropy"};
        DataType[] weightTypes = {DataType.DOUBLE, DataType.INT32};
        return BACKENDS.stream().flatMap(backend -> Arrays.stream(families).flatMap(family ->
                Arrays.stream(ALL_REDUCTIONS).flatMap(reduction ->
                        Arrays.stream(weightTypes).map(weightType -> Arguments.of(backend,
                                family + "_" + reduction + "_" + weightType + "_weights",
                                family, reduction, weightType)))));
    }

    /** Loss value plus the gradients of predictions and weights for one loss over rank-3 DOUBLE data. */
    private static Map<String, INDArray> lossValueAndGradients(String family, LossReduce reduction,
                                                                INDArray weightValues) {
        return lossValueAndGradients(family, reduction, weightValues, DataType.DOUBLE, true);
    }

    /**
     * Loss value plus the gradient of predictions for one loss over rank-3 data of {@code dataType}.
     * With {@code trainableWeights} the weights are a variable and their gradient is returned too;
     * otherwise they are a constant, as weights of a non-floating type have to be.
     */
    private static Map<String, INDArray> lossValueAndGradients(String family, LossReduce reduction,
                                                                INDArray weightValues, DataType dataType,
                                                                boolean trainableWeights) {
        long[] shape = {2, 2, 3};
        int length = elementCount(shape);
        double[] labelValues = new double[length];
        for (int i = 0; i < length; i++) {
            labelValues[i] = i % 2 == 0 ? 1.0 : 0.0;
        }

        SameDiff sd = SameDiff.create();
        SDVariable predictions = sd.var("predictions",
                Nd4j.create(sequence(length, 0.1, 0.06)).reshape(shape).castTo(dataType));
        SDVariable labels = sd.constant("labels", Nd4j.create(labelValues).reshape(shape).castTo(dataType));
        SDVariable weights = trainableWeights ? sd.var("weights", weightValues)
                : sd.constant("weights", weightValues);
        SDVariable loss = familyLoss(family, sd, labels, predictions, weights, reduction);

        Map<String, INDArray> ret = new HashMap<>();
        ret.put("loss", sd.outputSingle(null, loss.name()).dup());
        Map<String, INDArray> gradients = sd.calculateGradients(null,
                trainableWeights ? Arrays.asList("predictions", "weights") : Collections.singletonList("predictions"));
        ret.put("predictions", gradients.get("predictions").dup());
        if (trainableWeights) {
            ret.put("weights", gradients.get("weights").dup());
        }
        return ret;
    }

    private static SDVariable familyLoss(String family, SameDiff sd, SDVariable labels, SDVariable predictions,
                                         SDVariable weights, LossReduce reduction) {
        switch (family) {
            case "absoluteDifference":
                return sd.loss().absoluteDifference("loss", labels, predictions, weights, reduction);
            case "cosineDistance":
                return sd.loss().cosineDistance("loss", labels, predictions, weights, reduction, 2);
            case "hingeLoss":
                return sd.loss().hingeLoss("loss", labels, predictions, weights, reduction);
            case "huberLoss":
                return sd.loss().huberLoss("loss", labels, predictions, weights, reduction, 0.3);
            case "logLoss":
                return sd.loss().logLoss("loss", labels, predictions, weights, reduction, 1e-7);
            case "logPoisson":
                return sd.loss().logPoisson("loss", labels, predictions, weights, reduction, false);
            case "meanPairwiseSquaredError":
                return sd.loss().meanPairwiseSquaredError("loss", labels, predictions, weights, reduction);
            case "meanSquaredError":
                return sd.loss().meanSquaredError("loss", labels, predictions, weights, reduction);
            case "sigmoidCrossEntropy":
                return sd.loss().sigmoidCrossEntropy("loss", labels, predictions, weights, reduction, 0.0);
            case "softmaxCrossEntropy":
                return sd.loss().softmaxCrossEntropy("loss", labels, predictions, weights, reduction, 0.0);
            default:
                throw new IllegalArgumentException("Unknown loss family: " + family);
        }
    }

    private static Stream<Arguments> distillationCases() {
        return BACKENDS.stream().flatMap(backend -> Stream.of(
                Arguments.of(backend, "DistillationKL_2D", new long[]{2, 3}, false, false, "BOTH"),
                Arguments.of(backend, "DistillationKL_hardLabels_integer", new long[]{2, 3}, true, false, "BOTH"),
                Arguments.of(backend, "DistillationKL_3D_arrayInput", new long[]{2, 2, 3}, false, true, "BOTH"),
                Arguments.of(backend, "DistillationKL_student_nonzero_class_row_sum", new long[]{2, 2, 3},
                        false, true, "STUDENT_ONLY"),
                Arguments.of(backend, "DistillationKL_teacher_nonzero_class_row_sum", new long[]{2, 2, 3},
                        false, true, "TEACHER_ONLY")));
    }

    private static Stream<Arguments> ctcCases() {
        return BACKENDS.stream().map(backend -> Arguments.of(backend));
    }

    private static Stream<Arguments> hardLabelBackends() {
        return BACKENDS.stream().map(backend -> Arguments.of(backend));
    }

    private static Stream<Arguments> softmaxCrossEntropyWeightCases() {
        LossReduce[] reductions = {LossReduce.SUM, LossReduce.MEAN_BY_WEIGHT,
                LossReduce.MEAN_BY_NONZERO_WEIGHT_COUNT};
        String[] weightForms = {"SCALAR", "SCALAR_0D", "SCALAR_RANK_ONE", "SCALAR_OFFSET_VIEW", "RANK_ONE",
                "ROW_RANK_TWO", "COLUMN_RANK_TWO", "STRIDED_ROW_RANK_TWO"};
        return BACKENDS.stream().flatMap(backend -> Arrays.stream(weightForms).flatMap(weightForm ->
                Arrays.stream(reductions).map(reduction -> Arguments.of(backend,
                        "SoftmaxCrossEntropy_" + weightForm + "_" + reduction,
                        weightForm, reduction))));
    }

    private static SameDiff buildMseGraph(long[] shape, LossReduce reduction, boolean scalarWeights,
                                           boolean zeroDenominator) {
        int length = elementCount(shape);
        long[] weightShape = weightShape(shape, scalarWeights);
        int weightLength = scalarWeights ? 1 : Math.toIntExact(shape[0]);
        double[] weightValues = scalarWeights ? new double[]{0.7} : new double[]{0.45, 1.2};
        if (zeroDenominator) {
            Arrays.fill(weightValues, 0.0);
        }

        SameDiff sd = SameDiff.create();
        SDVariable predictions = sd.var("predictions", Nd4j.create(sequence(length, -0.35, 0.083)).reshape(shape));
        SDVariable labels = sd.var("labels", Nd4j.create(sequence(length, 0.6, -0.047)).reshape(shape));
        SDVariable weights = sd.var("weights", Nd4j.create(weightValues).reshape(weightShape));
        List<SDVariable> outputs = new MeanSquaredErrorLossBp(sd, reduction, predictions, weights, labels).outputs();
        SDVariable upstreamPredictions = sd.var("upstreamPredictions",
                Nd4j.create(sequence(length, 0.2, -0.019)).reshape(shape));
        SDVariable upstreamWeights = sd.var("upstreamWeights",
                Nd4j.create(sequence(weightLength, -0.3, 0.17)).reshape(weightShape));
        SDVariable upstreamLabels = sd.var("upstreamLabels",
                Nd4j.create(sequence(length, -0.15, 0.023)).reshape(shape));
        SDVariable objective = outputs.get(0).mul(upstreamPredictions).sum()
                .add(outputs.get(1).mul(upstreamWeights).sum())
                .add(outputs.get(2).mul(upstreamLabels).sum());
        objective.markAsLoss();
        return sd;
    }

    private static SameDiff buildDistillationGraph(long[] shape, boolean hardLabels, boolean arrayInputs,
                                                    String seedMode) {
        int length = elementCount(shape);
        int classes = Math.toIntExact(shape[shape.length - 1]);
        SameDiff sd = SameDiff.create();
        SDVariable student = sd.var("studentLeaf", Nd4j.create(classRows(shape, new double[][]{
                {-1.1, 0.25, 1.1}, {0.6, -0.9, 0.3}, {-0.45, 1.2, 0.05}, {0.85, -0.2, -1.0}
        })).reshape(shape));
        SDVariable teacher = sd.var("teacherLeaf", Nd4j.create(classRows(shape, new double[][]{
                {0.7, -0.8, 0.1}, {-0.15, 0.95, -0.7}, {1.05, -0.3, 0.45}, {-0.6, 0.2, 0.9}
        })).reshape(shape));
        if (arrayInputs) {
            student = student.add(0.0);
            teacher = teacher.add(0.0);
        }

        List<SDVariable> outputs;
        if (hardLabels) {
            int rows = length / classes;
            int[] labelValues = new int[rows];
            for (int i = 0; i < rows; i++) {
                labelValues[i] = (i + 1) % classes;
            }
            long[] labelShape = Arrays.copyOf(shape, shape.length - 1);
            SDVariable labels = sd.var("hardLabels", Nd4j.createFromArray(labelValues).reshape(labelShape));
            outputs = new DistillationKLLossBp(sd, student, teacher, labels, 2.5, 0.35).outputs();
        } else {
            outputs = new DistillationKLLossBp(sd, student, teacher, 2.5, 0.5).outputs();
        }

        double[] studentSeeds = classRows(shape, new double[][]{
                {0.7, 0.15, -0.05}, {-0.2, 0.6, 0.3}, {0.5, -0.1, 0.2}, {-0.4, 0.2, 0.5}
        });
        double[] teacherSeeds = classRows(shape, new double[][]{
                {0.2, 0.6, -0.1}, {-0.5, 0.1, 0.8}, {0.3, 0.4, -0.2}, {0.7, -0.1, 0.1}
        });
        if ("TEACHER_ONLY".equals(seedMode)) {
            Arrays.fill(studentSeeds, 0.0);
        } else if ("STUDENT_ONLY".equals(seedMode)) {
            Arrays.fill(teacherSeeds, 0.0);
        }
        SDVariable upstreamStudent = sd.var("upstreamStudent", Nd4j.create(studentSeeds).reshape(shape));
        SDVariable upstreamTeacher = sd.var("upstreamTeacher", Nd4j.create(teacherSeeds).reshape(shape));
        SDVariable objective = outputs.get(0).mul(upstreamStudent).sum()
                .add(outputs.get(1).mul(upstreamTeacher).sum());
        objective.markAsLoss();
        return sd;
    }

    private static INDArray softmaxWeights(String weightForm) {
        double[] exampleWeights = {0.35, 0.9, 1.4};
        switch (weightForm) {
            case "SCALAR":
                return Nd4j.create(new double[]{0.65}).reshape(1, 1);
            case "SCALAR_0D":
                return Nd4j.scalar(0.65);
            case "SCALAR_RANK_ONE":
                return Nd4j.create(new double[]{0.65});
            case "SCALAR_OFFSET_VIEW":
                return Nd4j.create(new double[][]{{-8.0, 0.65, -9.0}})
                        .get(NDArrayIndex.all(), NDArrayIndex.interval(1, 2));
            case "RANK_ONE":
                return Nd4j.create(exampleWeights);
            case "ROW_RANK_TWO":
                return Nd4j.create(exampleWeights).reshape(1, 3);
            case "COLUMN_RANK_TWO":
                return Nd4j.create(exampleWeights).reshape(3, 1);
            case "STRIDED_ROW_RANK_TWO":
                return Nd4j.create(new double[]{0.35, -8.0, 0.9, -9.0, 1.4, -10.0}).reshape(1, 6)
                        .get(NDArrayIndex.all(), NDArrayIndex.interval(0, 2, 6));
            default:
                throw new IllegalArgumentException("Unknown softmax weight form: " + weightForm);
        }
    }

    private static double scalarWeightCrossEntropyReference(INDArray logits, INDArray labels, double weight,
                                                             LossReduce reduction) {
        double weightedLoss = 0.0;
        for (long row = 0; row < logits.size(0); row++) {
            double maxLogit = Double.NEGATIVE_INFINITY;
            for (long c = 0; c < logits.size(1); c++) {
                maxLogit = Math.max(maxLogit, logits.getDouble(row, c));
            }
            double expSum = 0.0;
            for (long c = 0; c < logits.size(1); c++) {
                expSum += Math.exp(logits.getDouble(row, c) - maxLogit);
            }
            double logNormalizer = maxLogit + Math.log(expSum);
            double rowLoss = 0.0;
            for (long c = 0; c < logits.size(1); c++) {
                rowLoss += labels.getDouble(row, c) * (logNormalizer - logits.getDouble(row, c));
            }
            weightedLoss += weight * rowLoss;
        }

        if (reduction == LossReduce.SUM) {
            return weightedLoss;
        }
        if (reduction == LossReduce.MEAN_BY_WEIGHT) {
            return weight == 0.0 ? 0.0 : weightedLoss / (weight * logits.size(0));
        }
        return weight == 0.0 ? 0.0 : weightedLoss / logits.size(0);
    }

    private static double[] classRows(long[] shape, double[][] rows) {
        int classes = Math.toIntExact(shape[shape.length - 1]);
        int rowCount = elementCount(shape) / classes;
        double[] ret = new double[rowCount * classes];
        for (int row = 0; row < rowCount; row++) {
            for (int c = 0; c < classes; c++) {
                ret[row * classes + c] = rows[row % rows.length][c];
            }
        }
        return ret;
    }

    private static void assertZeroGradient(Map<String, INDArray> gradients, String variable, String caseName) {
        INDArray gradient = gradients.get(variable);
        assertNotNull(gradient, "Missing gradient for " + variable + " in " + caseName);
        assertArrayEquals(new double[Math.toIntExact(gradient.length())], gradient.toDoubleVector(), 0.0,
                "Expected the native zero-denominator branch for " + variable + " in " + caseName);
    }

    private static long[] weightShape(long[] inputShape, boolean scalarWeights) {
        if (scalarWeights) {
            return new long[]{1, 1};
        }
        long[] ret = new long[inputShape.length];
        ret[0] = inputShape[0];
        Arrays.fill(ret, 1, ret.length, 1L);
        return ret;
    }

    private static int elementCount(long[] shape) {
        long n = 1;
        for (long d : shape) {
            n *= d;
        }
        return Math.toIntExact(n);
    }

    private static double[] sequence(int length, double start, double step) {
        double[] ret = new double[length];
        for (int i = 0; i < length; i++) {
            ret[i] = start + step * i;
        }
        return ret;
    }

    private static String mseCaseName(long[] shape, LossReduce reduction, boolean scalarWeights) {
        return "MSE_" + reduction + "_" + weightName(scalarWeights) + "_" + Arrays.toString(shape);
    }

    private static String weightName(boolean scalarWeights) {
        return scalarWeights ? "scalarWeights" : "perExampleWeights";
    }
}
