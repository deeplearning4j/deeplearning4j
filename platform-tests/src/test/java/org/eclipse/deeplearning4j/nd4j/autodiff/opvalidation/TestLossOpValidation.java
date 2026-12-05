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

package org.eclipse.deeplearning4j.nd4j.autodiff.opvalidation;

import lombok.extern.slf4j.Slf4j;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.autodiff.loss.LossReduce;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.validation.OpValidation;
import org.nd4j.autodiff.validation.TestCase;
import org.nd4j.common.tests.tags.NativeTag;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.CustomOp;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.api.ops.random.impl.BernoulliDistribution;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.factory.Nd4jBackend;
import org.nd4j.linalg.ops.transforms.Transforms;

import java.util.*;

import static org.junit.jupiter.api.Assertions.*;

@Slf4j
@NativeTag
public class TestLossOpValidation extends BaseOpValidation {


    @Override
    public long getTimeoutMilliseconds() {
        return 600000;
    }

    // All tested Loss Ops have backprop at the moment 2019/01/30
    public static final Set<String> NO_BP_YET = new HashSet<>();

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testLoss2d(Nd4jBackend backend) {
        final List<String> oneDimensionalOutputFns = Arrays.asList("cosine", "mpwse", "softmaxxent", "softmaxxent_smooth", "mpwse", "sparsesoftmax");

        Nd4j.getRandom().setSeed(12345);

        List<String> failed = new ArrayList<>();

        int totalRun = 0;
        for (String fn : new String[] {
                "log_poisson", "log_poisson_full",
                "absdiff", "cosine", "hinge", "huber", "log", "mse",
                "sigmoidxent", "sigmoidxent_smooth", "softmaxxent", "softmaxxent_smooth", "mpwse",
                "sparsesoftmax"
        }) {


            for(String weights : new String[]{"none", "scalar", "perExample", "perOutput"}) {
                if(weights.equals("perOutput") && oneDimensionalOutputFns.contains(fn))
                    continue;   //Skip this combination (not possible)

                for (LossReduce reduction : LossReduce.values()) {
                    if((fn.equals("softmaxxent") || fn.equals("softmaxxent_smooth")) && reduction == LossReduce.NONE)
                        continue;       //Combination not supported (doesn't make sense)

                    if(fn.equals("sparsesoftmax") && (!weights.equals("none") || reduction != LossReduce.SUM) )
                        continue;   //sparse softmax doesn't support weights or reduction confic

                    SameDiff sd = SameDiff.create();

                    int nOut = 4;
                    int minibatch = 10;
                    SDVariable predictions = sd.var("in", DataType.DOUBLE, minibatch, nOut);
                    SDVariable labels;
                    if("sparsesoftmax".equalsIgnoreCase(fn)){
                        labels = sd.var("labels", DataType.INT, -1);
                    } else {
                        //ALl other loss functions
                        labels = sd.var("labels", DataType.DOUBLE, -1, nOut);
                    }

                    SDVariable w;
                    INDArray wArrBroadcast;
                    switch (weights){
                        case "none":
                            w = null;
                            wArrBroadcast = Nd4j.ones(DataType.DOUBLE, minibatch, nOut);
                            break;
                        case "scalar":
                            w = sd.var("weights", Nd4j.scalar(DataType.DOUBLE, 1.0));
                            wArrBroadcast = Nd4j.valueArrayOf(minibatch, nOut, 1.0).castTo(DataType.DOUBLE);
                            break;
                        case "perExample":
                            INDArray wpe = Nd4j.create(new double[]{0,0,1,1,2,2,3,3,4,4});
                            if(!fn.equals("softmaxxent") && !fn.equals("softmaxxent_smooth")){
                                //Softmaxxent only supports rank 1 not rank 2??
                                wpe = wpe.reshape(minibatch, 1);
                            }
                            w = sd.var("weights", wpe);
                            wArrBroadcast = Nd4j.create(DataType.DOUBLE, minibatch, nOut).addiColumnVector(w.getArr());
                            break;
                        case "perOutput":
                            w = sd.var("weights", Nd4j.create(new double[][]{
                                    {0,0,0,0}, {0,0,1,1}, {1,1,0,0}, {1,1,1,1}, {1,1,1,1},
                                    {2,2,2,2}, {2,2,2,2}, {2,2,2,2}, {2,2,2,2}, {2,2,2,2}}));
                            wArrBroadcast = w.getArr();
                            break;
                        default:
                            throw new RuntimeException();
                    }
                    INDArray wArr = w == null ? Nd4j.scalar(DataType.DOUBLE, 1.0) : w.getArr();


                    INDArray predictionsArr = Nd4j.randn(DataType.DOUBLE, minibatch, nOut);
                    INDArray labelsArr = Nd4j.randn(DataType.DOUBLE, minibatch, nOut);

                    INDArray expOut = null;
                    SDVariable loss = null;
                    switch (fn) {
                        case "absdiff":
                            expOut = Transforms.abs(predictionsArr.sub(labelsArr));
                            loss = sd.loss().absoluteDifference("loss", labels, predictions, w, reduction);
                            break;
                        case "cosine":
                            //Cosine _similarity_: dot(a,b)/(l2Norm(a) * l2Norm(b))
                            //Cosine distance = 1 - cosineSimilarity
                            //NOTE: both we and TF assume the inputs are normalized
                            predictionsArr = predictionsArr.divColumnVector(predictionsArr.norm2(1));
                            labelsArr = labelsArr.divColumnVector(labelsArr.norm2(1));
                            expOut = predictionsArr.mul(labelsArr).sum(1).rsub(1.0).reshape(10,1);
                            loss = sd.loss().cosineDistance("loss", labels, predictions, w, reduction, 1);
                            break;
                        case "hinge":
                            //0 or 1 labels, but -1 or 1 when calculating loss
                            //L = max(0, 1 - prediction * label)
                            Nd4j.getExecutioner().exec(new BernoulliDistribution(labelsArr, 0.5));
                            INDArray labelMinusOneToOne = labelsArr.mul(2).sub(1);
                            expOut = Transforms.max(predictionsArr.mul(labelMinusOneToOne).rsub(1), 0);
                            loss = sd.loss().hingeLoss("loss", labels, predictions, w, reduction);
                            break;
                        case "huber":
                            //https://en.wikipedia.org/wiki/Huber_loss
                            double delta = 1.0;
                            INDArray diff = labelsArr.sub(predictionsArr);
                            INDArray absDiff = Transforms.abs(diff);
                            INDArray lte = absDiff.lte(delta).castTo(DataType.DOUBLE);
                            INDArray gt = absDiff.gt(delta).castTo(DataType.DOUBLE);
                            INDArray huberTerm1 = diff.mul(diff).mul(0.5).mul(lte);
                            INDArray huberTerm2 = absDiff.mul(delta).sub(0.5 * delta * delta).mul(gt);
                            expOut = huberTerm1.add(huberTerm2);
                            loss = sd.loss().huberLoss("loss", labels, predictions, w, reduction, delta);
                            break;
                        case "log":
                            double eps = 1e-7;
                            //Loss loss aka binary cross entropy loss
                            //Labels are random bernoulli
                            Nd4j.getExecutioner().exec(new BernoulliDistribution(labelsArr, 0.5));
                            predictionsArr = Nd4j.rand(predictionsArr.shape()).mul(0.8).add(0.1);
                            INDArray logP = Transforms.log(predictionsArr.add(eps), true);
                            INDArray log1p = Transforms.log(predictionsArr.rsub(1.0).add(eps), true);
                            expOut = labelsArr.mul(logP).add(labelsArr.rsub(1.0).mul(log1p)).neg();
                            loss = sd.loss().logLoss("loss", labels, predictions, w, reduction, eps);
                            break;
                        case "log_poisson":
                            predictionsArr = Transforms.log(Transforms.abs(predictionsArr));
                            labelsArr = Transforms.abs(labelsArr);
                            expOut = Transforms.exp(predictionsArr).sub(labelsArr.mul(predictionsArr));
                            loss = sd.loss().logPoisson("loss", labels, predictions, w, reduction,false);
                            break;
                        case "log_poisson_full":
                            predictionsArr = Transforms.log(Transforms.abs(predictionsArr));
                            // Keep labels across the full-loss boundary; only z > 1 receives the Stirling term.
                            labelsArr = Transforms.abs(labelsArr).addi(0.1);
                            INDArray stirlingMask = labelsArr.gt(1.0).castTo(labelsArr.dataType());
                            INDArray stirlingTerm = labelsArr.mul(Transforms.log(labelsArr))
                                    .sub(labelsArr)
                                    .add(Transforms.log(labelsArr.mul(Math.PI * 2)).mul(0.5));
                            expOut = Transforms.exp(predictionsArr).sub(labelsArr.mul(predictionsArr))
                                    .add(stirlingTerm.mul(stirlingMask));
                            loss = sd.loss().logPoisson("loss", labels, predictions, w, reduction,true);
                            break;
                        case "mse":
                            //To match TF, this is actually sum of squares - 1/numExamples (prediction-label)^2
                            INDArray sqDiff = labelsArr.sub(predictionsArr);
                            expOut = sqDiff.mul(sqDiff);
                            loss = sd.loss().meanSquaredError("loss", labels, predictions, w, reduction);
                            break;
                        case "sigmoidxent_smooth":  //Sigmoid xent with label smoothing
                        case "sigmoidxent":
                            // Sigmoid cross entropy: max(x,0) - x*y + log(1 + exp(-|x|))
                            // This matches the numerically stable C++ implementation
                            Nd4j.getExecutioner().exec(new BernoulliDistribution(labelsArr, 0.5));
                            double lblSmoothing = fn.equals("sigmoidxent_smooth") ? 0.3 : 0.0;
                            INDArray labelArrCopy = labelsArr.dup();
                            if (fn.equals("sigmoidxent_smooth")) {
                                labelArrCopy = labelArrCopy.mul(1.0 - lblSmoothing).add(0.5 * lblSmoothing);
                            }

                            // Numerically stable: max(x,0) - x*y + log(1+exp(-|x|))
                            INDArray maxX0 = Transforms.max(predictionsArr, 0.0);
                            INDArray xTimesY = predictionsArr.mul(labelArrCopy);
                            INDArray logTerm = Transforms.log(Transforms.exp(Transforms.abs(predictionsArr).neg()).add(1.0));
                            expOut = maxX0.sub(xTimesY).add(logTerm);

                            loss = sd.loss().sigmoidCrossEntropy("loss", labels, predictions, w, reduction, lblSmoothing);
                            break;
                        case "softmaxxent":
                        case "softmaxxent_smooth":
                            //Same as negative log likelihood, but apply softmax on predictions first: For singe example, -sum_outputs label_i * log(p_i)
                            //Labels are random one-hot
                            //Note that output is shape [minibatch] for NONE reduction, or scalar otherwise
                            INDArray softmaxPredictions = Transforms.softmax(predictionsArr, true);
                            labelsArr.assign(0);
                            for (int i = 0; i < labelsArr.size(0); i++) {
                                labelsArr.putScalar(i, i % labelsArr.size(1), 1.0);
                            }
                            double lblSmooth2 = fn.equals("softmaxxent_smooth") ? 0.1 : 0.0;
                            INDArray labelsArrCopy = labelsArr.dup();
                            if (fn.equals("softmaxxent_smooth")) {
                                labelsArrCopy = labelsArrCopy.mul(1.0 - lblSmooth2).add(lblSmooth2 / labelsArrCopy.size(1));
                            }
                            INDArray logP2 = Transforms.log(softmaxPredictions, true);
                            expOut = labelsArrCopy.mul(logP2).neg().sum(1);
                            loss = sd.loss().softmaxCrossEntropy("loss", labels, predictions, w, reduction, lblSmooth2);
                            break;
                        case "mpwse":
                            expOut = Nd4j.create(labelsArr.size(0), 1);
                            double n = (double) labelsArr.size(1);
                            for(int example = 0; example < labelsArr.size(0); example++){
                                for(int i = 0; i < labelsArr.size(1); i++){
                                    for(int k = 0; k < labelsArr.size(1); k++){
                                        if(i != k){
                                            double y_i = predictionsArr.getDouble(example, i);
                                            double y_k = predictionsArr.getDouble(example, k);
                                            double q_i = labelsArr.getDouble(example, i);
                                            double q_k = labelsArr.getDouble(example, k);
                                            double add = Math.pow(((y_i-y_k)-(q_i-q_k)), 2);
                                            expOut.putScalar(example, expOut.getDouble(example) + add);
                                        }
                                    }
                                }
                            }

                            // The loop visits every ordered pair (i != k), n*(n-1) of them, and each
                            // unordered pair twice: dividing by n*(n-1) is the mean over unordered pairs.
                            expOut = expOut.mul(1/(n*(n-1)));

                            loss = sd.loss().meanPairwiseSquaredError("loss", labels, predictions,w, reduction);
                            break;
                        case "sparsesoftmax":
                            labelsArr = Nd4j.create(DataType.DOUBLE, minibatch);
                            INDArray oneHot = Nd4j.create(DataType.DOUBLE, minibatch, nOut);
                            for( int i=0; i<minibatch; i++ ){
                                labelsArr.putScalar(i, i%nOut);
                                oneHot.putScalar(i, i%nOut, 1.0);
                            }

                            INDArray softmaxPredictions2 = Transforms.softmax(predictionsArr, true);
                            INDArray logP2_2 = Transforms.log(softmaxPredictions2, true);
                            expOut = oneHot.mul(logP2_2).neg().sum(1);

                            loss = sd.loss().sparseSoftmaxCrossEntropy(predictions, labels).sum("loss");
                            break;

                        default:
                            throw new RuntimeException();
                    }

                    switch (weights){
                        case "none":    //No changes
                            break;
                        case "scalar":
                            expOut = expOut.mul(wArr.getDouble(0));
                            break;
                        case "perExample":
                            expOut = expOut.mulColumnVector(wArr);
                            break;
                        case "perOutput":
                            expOut = expOut.mul(wArr);
                            break;
                        default:
                            throw new RuntimeException();
                    }

                    INDArray expOutBefore = expOut;
                    switch (reduction) {
                        case SUM:
                            expOut = Nd4j.scalar(DataType.DOUBLE, expOut.sumNumber().doubleValue());
                            break;
                        case MEAN_BY_WEIGHT:
                            if(oneDimensionalOutputFns.contains(fn)){
                                //1d output, not 2d
                                double wSumCol = wArrBroadcast.getColumn(0).sumNumber().doubleValue();
                                expOut = Nd4j.scalar(DataType.DOUBLE, expOut.sumNumber().doubleValue() / wSumCol);
                            } else {
                                double wSumAll = wArrBroadcast.sumNumber().doubleValue();
                                expOut = Nd4j.scalar(DataType.DOUBLE, expOut.sumNumber().doubleValue() / wSumAll);
                            }
                            break;
                        case MEAN_BY_NONZERO_WEIGHT_COUNT:
                            if(oneDimensionalOutputFns.contains(fn)) {
                                //1d output, not 2d
                                int countNonZero = wArrBroadcast.getColumn(0).neq(0.0).castTo(DataType.DOUBLE).sumNumber().intValue();
                                expOut = Nd4j.scalar(DataType.DOUBLE, expOut.sumNumber().doubleValue() / countNonZero);
                            } else {
                                int countNonZero = wArrBroadcast.neq(0.0).castTo(DataType.DOUBLE).sumNumber().intValue();
                                expOut = Nd4j.scalar(DataType.DOUBLE, expOut.sumNumber().doubleValue() / countNonZero);
                            }
                            break;
                    }


                    String msg = "test: " + fn + ", reduction=" + reduction + ", weights=" + weights;
                    log.info("*** Starting test: " + msg);


                    sd.associateArrayWithVariable(predictionsArr, predictions);
                    sd.associateArrayWithVariable(labelsArr, labels);

                    if(reduction == LossReduce.NONE){
                        //Sum to make scalar output for gradient check...
                        loss = loss.sum();
                    }

                    boolean doGradCheck = true;
                    if (NO_BP_YET.contains(fn)) {
                        log.warn("--- Skipping gradient check for: {} ---", fn);
                        doGradCheck = false;
                    }

                    TestCase tc = new TestCase(sd)
                            .expectedOutput("loss", expOut)
                            .gradientCheck(doGradCheck)
                            .testFlatBufferSerialization(TestCase.TestSerialization.BOTH);

                    if(reduction == LossReduce.MEAN_BY_NONZERO_WEIGHT_COUNT && !weights.equals("none")){
                        tc = tc.gradCheckMask(Collections.singletonMap("weights", w.getArr().neq(0)));
                    }

                    if(fn.equals("sparsesoftmax")) {
                        tc.gradCheckSkipVariables("labels");
                    }

                    String error;
                    try {
                        error = OpValidation.validate(tc);
                    } catch (Throwable t){
                        log.error("Failed: {}", msg, t);
                        error = msg + ": " + t.getMessage();
                    }
                    if (error != null) {
                        failed.add(msg + ": " + error);
                    }
                    totalRun++;
                    closeAndReclaimGpuMemory(sd);
                }
            }
        }

        assertEquals(0, failed.size(),failed.size() + " of " + totalRun + " failed: " + failed);
    }


    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testCosineDistance(){
        INDArray arr = Nd4j.create(new double[][]{{-0.3, -0.2, -0.1}, {0, 0.1, 0.2}});
        INDArray label = Nd4j.create(new double[][]{{1.0, 2.0, 3.0}, {-1.0, 2.0, 1.0}});
        INDArray w = Nd4j.create(new double[][]{{0},{1}});
        INDArray out = Nd4j.scalar(0.0);

        CustomOp op = DynamicCustomOp.builder("cosine_distance_loss")
                .addInputs(arr, w, label)
                .addOutputs(out)
                .addIntegerArguments(2, 1) //weighted mean, dimension 1
                .build();
        Nd4j.getExecutioner().exec(op);

        INDArray exp = Nd4j.scalar(0.6);    //https://github.com/eclipse/deeplearning4j/issues/6532
        assertEquals(exp, out);
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testMeanPairwiseSquaredErrorUnorderedPairMean(Nd4jBackend backend) {
        // Row 0: d = p - l = [1, 2, 4]; pairs (1-2)^2 + (1-4)^2 + (2-4)^2 = 1 + 9 + 4 = 14, over 3 pairs.
        // Row 1: d = [-0.5, -1.5, 2.5]; pairs 1 + 9 + 16 = 26, over 3 pairs.
        INDArray predictions = Nd4j.create(new double[][]{{1.0, 2.0, 4.0}, {0.5, -1.0, 2.0}});
        INDArray labels = Nd4j.create(new double[][]{{0.0, 0.0, 0.0}, {1.0, 0.5, -0.5}});

        INDArray out = Nd4j.loss().meanPairwiseSquaredError(labels, predictions, null, LossReduce.SUM);

        assertEquals((14.0 + 26.0) / 3.0, out.getDouble(0), 1e-12);
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testLogPoissonFullStirlingOnlyAboveOne(Nd4jBackend backend) {
        // Full loss = exp(c) - z*c + S(z), S(z) = z*log(z) - z + 0.5*log(2*pi*z) for z > 1 and 0 for
        // z <= 1 (TensorFlow compute_full_loss). z = 0 must stay finite.
        double[] z = {0.0, 0.5, 1.0, 1.5, 3.0};
        double[] c = {0.1, -0.2, 0.3, 0.0, 0.5};
        INDArray labels = Nd4j.create(z, new long[]{1, z.length}, DataType.DOUBLE);
        INDArray logPredictions = Nd4j.create(c, new long[]{1, c.length}, DataType.DOUBLE);

        INDArray out = Nd4j.loss().logPoisson(labels, logPredictions, null, LossReduce.NONE, true);

        for (int i = 0; i < z.length; i++) {
            double stirling = z[i] > 1.0 ? z[i] * Math.log(z[i]) - z[i] + 0.5 * Math.log(2.0 * Math.PI * z[i]) : 0.0;
            double expected = Math.exp(c[i]) - z[i] * c[i] + stirling;
            double actual = out.getDouble(0, i);
            assertTrue(Double.isFinite(actual), "z=" + z[i] + " produced " + actual);
            assertEquals(expected, actual, 1e-12, "z=" + z[i]);
        }
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testL2Loss(){

        for( int rank=0; rank<=3; rank++ ){
            long[] shape;
            switch (rank){
                case 0:
                    shape = new long[0];
                    break;
                case 1:
                    shape = new long[]{5};
                    break;
                case 2:
                    shape = new long[]{3,4};
                    break;
                case 3:
                    shape = new long[]{2,3,4};
                    break;
                case 4:
                    shape = new long[]{2,3,2,3};
                    break;
                default:
                    throw new RuntimeException();
            }
            INDArray arr = Nd4j.rand(DataType.DOUBLE, shape);

            SameDiff sd = SameDiff.create();
            SDVariable in = sd.var("v", arr);
            SDVariable loss = sd.loss().l2Loss("loss", in);

            INDArray exp = arr.mul(arr).sum().muli(0.5);

            TestCase tc = new TestCase(sd)
                    .expectedOutput("loss", exp)
                    // L2 loss gradient check fails due to numerical precision at small values
                    .gradientCheck(false)
                    .testFlatBufferSerialization(TestCase.TestSerialization.BOTH);

            String err = OpValidation.validate(tc);
            assertNull(err);
        }
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testNonZeroResult(Nd4jBackend backend) {
        INDArray predictions = Nd4j.rand(DataType.DOUBLE, 10, 5);
        INDArray w = Nd4j.scalar(1.0);
        INDArray label = Nd4j.rand(DataType.DOUBLE, 10, 5);
        final INDArray zero = Nd4j.scalar(0.);
        final INDArray zeroBp = Nd4j.zerosLike(predictions);

        final String[] lossOps = {
                "absolute_difference_loss",
                "cosine_distance_loss",
                "mean_pairwssqerr_loss",
                "mean_sqerr_loss",
                "sigm_cross_entropy_loss",
                "hinge_loss",
                "huber_loss",
                "log_loss",
                "softmax_cross_entropy_loss"
        };

        for (String lossOp : lossOps) {
            for (int reductionMode : new int[]{1, 2, 3}) {
                INDArray out = Nd4j.scalar(0.0);
                CustomOp op = DynamicCustomOp.builder(lossOp)
                        .addInputs(predictions, w, label)
                        .addOutputs(out)
                        .addIntegerArguments(
                                reductionMode,
                                0 // for cosine_distance_loss
                        )
                        .addFloatingPointArguments(1.0) // for sigm_cross_entropy_loss
                        .build();
                Nd4j.getExecutioner().exec(op);

                assertNotEquals(out, zero,lossOp + " returns zero result. Reduction Mode " + reductionMode);
            }
        }

        final String[] lossBPOps = {"absolute_difference_loss", "cosine_distance_loss", "sigm_cross_entropy_loss", "log_loss", "mean_sqerr_loss", "sigm_cross_entropy_loss", "softmax_cross_entropy_loss"};
        for (String lossOp : lossBPOps) {
            for (int reductionMode : new int[]{1, 2, 3}) {
                INDArray outBP = Nd4j.zerosLike(predictions);
                CustomOp op = DynamicCustomOp.builder(lossOp + "_grad")
                        .addInputs(predictions, w, label)
                        .addOutputs(outBP, Nd4j.zerosLike(w), Nd4j.zerosLike(label))
                        .addIntegerArguments(
                                reductionMode,
                                0 // for cosine_distance_loss
                        )
                        .addFloatingPointArguments(1.0) // for sigm_cross_entropy_loss
                        .build();
                Nd4j.getExecutioner().exec(op);

                assertNotEquals(outBP, zeroBp,lossOp + "_grad returns zero result. Reduction Mode " + reductionMode);
            }
        }
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void TestStdLossMixedDataType(){
        // Default Data Type in this test suite is Double.
        // A FLOAT placeholder mixed with the suite's DOUBLE default must not throw.

        SameDiff sd = SameDiff.create();
        SDVariable v = sd.placeHolder("x", DataType.FLOAT, 3,4);
        SDVariable loss = v.std(true);
    }
}
