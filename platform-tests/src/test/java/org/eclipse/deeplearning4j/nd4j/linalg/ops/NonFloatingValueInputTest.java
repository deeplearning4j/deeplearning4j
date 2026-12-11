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

package org.eclipse.deeplearning4j.nd4j.linalg.ops;

import org.junit.jupiter.api.Tag;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.internal.SameDiffOp;
import org.nd4j.common.tests.tags.NativeTag;
import org.nd4j.common.tests.tags.TagNames;
import org.nd4j.linalg.BaseNd4jTestWithBackends;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.api.ops.custom.FusedBatchNorm;
import org.nd4j.linalg.api.ops.impl.layers.convolution.DeConv2DTF;
import org.nd4j.linalg.api.ops.impl.layers.convolution.DeConv3DTF;
import org.nd4j.linalg.api.ops.impl.layers.convolution.config.Conv1DConfig;
import org.nd4j.linalg.api.ops.impl.layers.convolution.config.Conv2DConfig;
import org.nd4j.linalg.api.ops.impl.layers.convolution.config.Conv3DConfig;
import org.nd4j.linalg.api.ops.impl.layers.convolution.config.DeConv2DConfig;
import org.nd4j.linalg.api.ops.impl.layers.convolution.config.DeConv3DConfig;
import org.nd4j.linalg.api.ops.impl.layers.convolution.config.PaddingMode;
import org.nd4j.linalg.api.ops.impl.loss.L2Loss;
import org.nd4j.linalg.api.ops.impl.reduce.NormalizeMoments;
import org.nd4j.linalg.api.ops.impl.scalar.RectifiedLinearDerivative;
import org.nd4j.linalg.api.ops.impl.transforms.custom.DoraMatMul;
import org.nd4j.linalg.api.ops.impl.transforms.custom.FusedGELUBp;
import org.nd4j.linalg.api.ops.impl.transforms.custom.LohaMatMul;
import org.nd4j.linalg.api.ops.impl.transforms.custom.LokrMatMul;
import org.nd4j.linalg.api.ops.impl.transforms.custom.LoraMatMul;
import org.nd4j.linalg.api.ops.impl.transforms.custom.SiLUBp;
import org.nd4j.linalg.api.ops.impl.transforms.custom.SquaredReLUBp;
import org.nd4j.linalg.api.ops.impl.transforms.gradient.CubeBp;
import org.nd4j.linalg.api.ops.impl.transforms.gradient.EluBp;
import org.nd4j.linalg.api.ops.impl.transforms.gradient.HardSigmoidBp;
import org.nd4j.linalg.api.ops.impl.transforms.gradient.HardTanhBp;
import org.nd4j.linalg.api.ops.impl.transforms.gradient.LeakyReLUBp;
import org.nd4j.linalg.api.ops.impl.transforms.gradient.LogSoftMaxDerivative;
import org.nd4j.linalg.api.ops.impl.transforms.gradient.RationalTanhBp;
import org.nd4j.linalg.api.ops.impl.transforms.gradient.RectifiedTanhBp;
import org.nd4j.linalg.api.ops.impl.transforms.gradient.Relu6Derivative;
import org.nd4j.linalg.api.ops.impl.transforms.gradient.SeluBp;
import org.nd4j.linalg.api.ops.impl.transforms.gradient.SigmoidDerivative;
import org.nd4j.linalg.api.ops.impl.transforms.gradient.SoftPlusBp;
import org.nd4j.linalg.api.ops.impl.transforms.gradient.SoftSignBp;
import org.nd4j.linalg.api.ops.impl.transforms.gradient.TanhDerivative;
import org.nd4j.linalg.api.ops.impl.transforms.gradient.ThresholdReluBp;
import org.nd4j.linalg.api.ops.impl.transforms.pairwise.arithmetic.RealDivOp;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.factory.Nd4jBackend;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.function.BiFunction;
import java.util.function.Function;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Ops whose descriptor admits any input type with a floating output (realdiv, normalize_moments, l2_loss, and the
 * adapter products lora_matmul, dora_matmul, loha_matmul and lokr_matmul, and the convolution products
 * pointwise_conv2d, deconv2d_tf and deconv3d_tf, and adjust_contrast, log_softmax_bp, batchnorm_bp,
 * fused_batch_norm, clip_by_global_norm and the activation gradients). A non-floating value operand is converted to
 * the floating output type: it is never rejected and never computed in its integer type. The adapter products and
 * fused_batch_norm take the join of their floating input types, so no floating input is narrowed either;
 * clip_by_global_norm clips each array in its own floating type and reports the norm in the join. adjust_contrast,
 * log_softmax_bp and the activation gradients keep a floating first input's own type, and beside a non-floating
 * first input take the join of their other floating value inputs.
 * Every op leaves its inputs as they were.
 */
@NativeTag
@Tag(TagNames.CUSTOM_FUNCTIONALITY)
public class NonFloatingValueInputTest extends BaseNd4jTestWithBackends {

    private static final DataType[] NON_FLOATING = {DataType.BOOL, DataType.INT8, DataType.UINT8, DataType.INT16,
            DataType.UINT16, DataType.INT32, DataType.UINT32, DataType.INT64, DataType.UINT64};

    private static INDArray[] exec(DynamicCustomOp op) {
        INDArray[] out = Nd4j.exec(op);
        Nd4j.getExecutioner().commit();
        return out;
    }

    /** The values an array holds, in C order, as doubles (BOOL holds every non-zero entry as 1). */
    private static double[] held(INDArray array) {
        return array.castTo(DataType.DOUBLE).ravel().toDoubleVector();
    }

    private static String describe(INDArray array) {
        return array.dataType() + Arrays.toString(array.shape());
    }

    private static void checkUnchanged(List<String> failures, String what, INDArray before, INDArray after) {
        if (before.dataType() != after.dataType() || !before.equals(after))
            failures.add(what + ": an input changed");
    }

    private static void checkValues(List<String> failures, String what, INDArray actual, DataType expectedType,
                                    double[] expected) {
        if (actual.dataType() != expectedType)
            failures.add(what + ": output type " + actual.dataType() + " vs " + expectedType);
        double[] values = held(actual);
        if (values.length != expected.length) {
            failures.add(what + ": " + values.length + " values vs " + expected.length);
            return;
        }
        for (int i = 0; i < expected.length; i++) {
            if (!(Math.abs(values[i] - expected[i]) <= 1e-6 * Math.max(1, Math.abs(expected[i])))) {
                failures.add(what + ": " + Arrays.toString(values) + " vs " + Arrays.toString(expected));
                return;
            }
        }
    }

    /**
     * x / y where y is the same shape, a scalar or a trailing-dimension vector. {@code javaShapes} runs the op class
     * whose output shape and type are computed in Java; otherwise native's shape function allocates the output.
     */
    private static void checkQuotient(List<String> failures, INDArray x, INDArray y, DataType expectedType,
                                      boolean javaShapes) {
        String what = "realdiv (" + (javaShapes ? "RealDivOp" : "by name") + ") " + describe(x) + " / " + describe(y);
        INDArray xBefore = x.dup();
        INDArray yBefore = y.dup();
        double[] numerators = held(x);
        double[] divisors = held(y);
        double[] expected = new double[numerators.length];
        for (int i = 0; i < expected.length; i++)
            expected[i] = numerators[i] / divisors[i % divisors.length];
        try {
            DynamicCustomOp op = javaShapes ? new RealDivOp(new INDArray[]{x, y}, new INDArray[]{})
                    : DynamicCustomOp.builder("realdiv").addInputs(x, y).build();
            INDArray out = exec(op)[0];
            checkUnchanged(failures, what, xBefore, x);
            checkUnchanged(failures, what, yBefore, y);
            checkValues(failures, what, out, expectedType, expected);
        } catch (RuntimeException e) {
            failures.add(what + ": " + e);
        }
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void realdivOfNonFloatingOperandsIsTheRealQuotient(Nd4jBackend backend) {
        DataType floating = Nd4j.defaultFloatingPointType();
        INDArray numerators = Nd4j.createFromArray(new double[][]{{7, 1}, {9, 5}});
        INDArray[] divisors = {Nd4j.createFromArray(new double[][]{{2, 4}, {3, 5}}), Nd4j.scalar(2.0),
                Nd4j.createFromArray(new double[]{2, 4})};
        List<String> failures = new ArrayList<>();
        for (DataType dtype : NON_FLOATING) {
            for (INDArray divisor : divisors) {
                for (boolean javaShapes : new boolean[]{false, true}) {
                    // both operands non-floating: the default floating type, the quotient never truncated
                    checkQuotient(failures, numerators.castTo(dtype), divisor.castTo(dtype), floating, javaShapes);
                    // one floating operand: its type
                    checkQuotient(failures, numerators.castTo(dtype), divisor.dup(), DataType.DOUBLE, javaShapes);
                    checkQuotient(failures, numerators.dup(), divisor.castTo(dtype), DataType.DOUBLE, javaShapes);
                }
            }
        }
        assertTrue(failures.isEmpty(), failures.size() + " failures:\n" + String.join("\n", failures));
    }

    private static void checkNormalizedMoments(List<String> failures, INDArray counts, INDArray means,
                                               INDArray variances, double shift, DataType expectedType) {
        String what = "normalize_moments counts " + describe(counts) + " means " + describe(means) + " variances "
                + describe(variances) + " shift " + shift;
        INDArray countsBefore = counts.dup();
        INDArray meansBefore = means.dup();
        INDArray variancesBefore = variances.dup();
        double[] count = held(counts);
        double[] meanSums = held(means);
        double[] varianceSums = held(variances);
        double[] expectedMeans = new double[meanSums.length];
        double[] expectedVariances = new double[meanSums.length];
        for (int i = 0; i < meanSums.length; i++) {
            double mean = meanSums[i] / count[i % count.length];
            expectedVariances[i] = varianceSums[i] / count[i % count.length] - mean * mean;
            expectedMeans[i] = mean + shift;
        }
        try {
            INDArray[] out = exec(DynamicCustomOp.builder("normalize_moments").addInputs(counts, means, variances)
                    .addFloatingPointArguments(shift).build());
            checkUnchanged(failures, what, countsBefore, counts);
            checkUnchanged(failures, what, meansBefore, means);
            checkUnchanged(failures, what, variancesBefore, variances);
            checkValues(failures, what + " mean", out[0], expectedType, expectedMeans);
            checkValues(failures, what + " variance", out[1], expectedType, expectedVariances);
        } catch (RuntimeException e) {
            failures.add(what + ": " + e);
        }
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void normalizeMomentsOfNonFloatingStatistics(Nd4jBackend backend) {
        DataType floating = Nd4j.defaultFloatingPointType();
        INDArray counts = Nd4j.scalar(4.0);
        INDArray countsPerElement = Nd4j.createFromArray(new double[]{4, 2, 5});
        INDArray means = Nd4j.createFromArray(new double[]{8, 12, 20});
        INDArray variances = Nd4j.createFromArray(new double[]{40, 80, 100});
        List<String> failures = new ArrayList<>();
        for (double shift : new double[]{0.0, 0.5}) {
            for (DataType dtype : NON_FLOATING) {
                // every statistic non-floating: both outputs in the default floating type
                checkNormalizedMoments(failures, counts.castTo(dtype), means.castTo(dtype), variances.castTo(dtype),
                        shift, floating);
                checkNormalizedMoments(failures, countsPerElement.castTo(dtype), means.castTo(dtype),
                        variances.castTo(dtype), shift, floating);
                // a non-floating count of floating sums: the sums' type
                checkNormalizedMoments(failures, counts.castTo(dtype), means.castTo(DataType.FLOAT),
                        variances.castTo(DataType.FLOAT), shift, DataType.FLOAT);
                // a floating count of non-floating sums: the default floating type
                checkNormalizedMoments(failures, counts.dup(), means.castTo(dtype), variances.castTo(dtype), shift,
                        floating);
            }
        }
        assertTrue(failures.isEmpty(), failures.size() + " failures:\n" + String.join("\n", failures));
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void sameDiffInfersTheFloatingOutputTypeOfNonFloatingOperands(Nd4jBackend backend) {
        DataType floating = Nd4j.defaultFloatingPointType();
        SameDiff sd = SameDiff.create();
        SDVariable numerators = sd.constant("numerators", Nd4j.createFromArray(new int[]{7, 1, 9, 5}));
        SDVariable divisors = sd.constant("divisors", Nd4j.createFromArray(new int[]{2, 4, 3, 5}));
        SDVariable quotient = new RealDivOp(sd, new SDVariable[]{numerators, divisors}, false).outputVariable();
        assertEquals(floating, quotient.dataType(), "realdiv");
        assertArrayEquals(new double[]{3.5, 0.25, 3.0, 1.0}, held(quotient.eval()), 1e-6, "realdiv");

        SDVariable intCounts = sd.constant("intCounts", Nd4j.scalar(4));
        SDVariable intMeans = sd.constant("intMeans", Nd4j.createFromArray(new int[]{8, 12, 20}));
        SDVariable intVariances = sd.constant("intVariances", Nd4j.createFromArray(new int[]{40, 80, 100}));
        SDVariable[] ofInts = new NormalizeMoments(sd, intCounts, intMeans, intVariances, 0.0).outputVariables();
        assertEquals(floating, ofInts[0].dataType(), "normalize_moments mean of INT statistics");
        assertEquals(floating, ofInts[1].dataType(), "normalize_moments variance of INT statistics");
        assertArrayEquals(new double[]{2, 3, 5}, held(ofInts[0].eval()), 1e-6, "normalize_moments mean");
        assertArrayEquals(new double[]{6, 11, 0}, held(ofInts[1].eval()), 1e-6, "normalize_moments variance");

        // the outputs take the sums' floating type, whatever the count's type
        SDVariable longCounts = sd.constant("longCounts", Nd4j.scalar(4L));
        SDVariable doubleMeans = sd.constant("doubleMeans", Nd4j.createFromArray(new double[]{8, 12, 20}));
        SDVariable doubleVariances = sd.constant("doubleVariances", Nd4j.createFromArray(new double[]{40, 80, 100}));
        SDVariable[] ofDoubles =
                new NormalizeMoments(sd, longCounts, doubleMeans, doubleVariances, 0.0).outputVariables();
        assertEquals(DataType.DOUBLE, ofDoubles[0].dataType(), "normalize_moments mean of DOUBLE sums");
        assertEquals(DataType.DOUBLE, ofDoubles[1].dataType(), "normalize_moments variance of DOUBLE sums");
        assertArrayEquals(new double[]{2, 3, 5}, held(ofDoubles[0].eval()), 1e-6, "normalize_moments mean");
        assertArrayEquals(new double[]{6, 11, 0}, held(ofDoubles[1].eval()), 1e-6, "normalize_moments variance");
    }

    /**
     * An adapter product of a non-floating activation: the type and values the same activation gives when it is
     * passed in the base weight's floating type.
     */
    private static void checkAdapterProduct(List<String> failures, String name,
                                            Function<INDArray, DynamicCustomOp> product, INDArray activation,
                                            DataType weightType) {
        for (DataType dtype : NON_FLOATING) {
            INDArray x = activation.castTo(dtype);
            INDArray before = x.dup();
            String what = name + " of a " + describe(x) + " activation, " + weightType + " weights";
            try {
                double[] expected = held(exec(product.apply(x.castTo(weightType)))[0]);
                INDArray out = exec(product.apply(x))[0];
                checkUnchanged(failures, what, before, x);
                checkValues(failures, what, out, weightType, expected);
            } catch (RuntimeException e) {
                failures.add(what + ": " + e);
            }
        }
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void adapterProductsOfNonFloatingActivations(Nd4jBackend backend) {
        INDArray activation = Nd4j.createFromArray(new double[][]{{1, 2, 3}, {4, 5, 6}});
        INDArray sequence = Nd4j.createFromArray(new double[][][]{{{1, 2, 3}, {4, 5, 6}}, {{7, 0, 2}, {3, 1, 5}}});
        List<String> failures = new ArrayList<>();
        for (DataType weightType : new DataType[]{DataType.FLOAT, DataType.DOUBLE}) {
            INDArray weight = Nd4j.createFromArray(new double[][]{{0.5, -0.25, 1.5}, {0.125, 2.5, -0.75}})
                    .castTo(weightType);
            INDArray a = Nd4j.createFromArray(new double[][]{{0.5, 0.25, -0.5}}).castTo(weightType);
            INDArray b = Nd4j.createFromArray(new double[][]{{1.5}, {-0.5}}).castTo(weightType);
            INDArray a2 = Nd4j.createFromArray(new double[][]{{0.75, -1.5, 0.25}}).castTo(weightType);
            INDArray b2 = Nd4j.createFromArray(new double[][]{{0.5}, {1.25}}).castTo(weightType);
            INDArray magnitude = Nd4j.createFromArray(new double[]{1.5, 0.75}).castTo(weightType);
            INDArray lokrC = Nd4j.createFromArray(new double[][]{{1.5}, {-0.5}}).castTo(weightType);
            INDArray lokrB = Nd4j.createFromArray(new double[][]{{0.5}}).castTo(weightType);
            checkAdapterProduct(failures, "lora_matmul", x -> new LoraMatMul(x, weight, a, b, 0.5, true), activation,
                    weightType);
            checkAdapterProduct(failures, "lora_matmul (rank 3)", x -> new LoraMatMul(x, weight, a, b, 0.5, true),
                    sequence, weightType);
            checkAdapterProduct(failures, "dora_matmul", x -> new DoraMatMul(x, weight, a, b, magnitude, 0.5),
                    activation, weightType);
            checkAdapterProduct(failures, "loha_matmul", x -> new LohaMatMul(x, weight, a, b, a2, b2, 0.5, true),
                    activation, weightType);
            checkAdapterProduct(failures, "lokr_matmul", x -> new LokrMatMul(x, weight, lokrC, a, lokrB, 2, 1, 0.5,
                    true), activation, weightType);
        }
        assertTrue(failures.isEmpty(), failures.size() + " failures:\n" + String.join("\n", failures));
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void sameDiffInfersTheWeightTypeOfANonFloatingActivation(Nd4jBackend backend) {
        SameDiff sd = SameDiff.create();
        SDVariable activation = sd.constant("activation", Nd4j.createFromArray(new int[][]{{1, 2, 3}, {4, 5, 6}}));
        SDVariable weight = sd.constant("weight",
                Nd4j.createFromArray(new float[][]{{0.5f, -0.25f, 1.5f}, {0.125f, 2.5f, -0.75f}}));
        SDVariable a = sd.constant("a", Nd4j.createFromArray(new float[][]{{0.5f, 0.25f, -0.5f}}));
        SDVariable b = sd.constant("b", Nd4j.createFromArray(new float[][]{{1.5f}, {-0.5f}}));
        SDVariable a2 = sd.constant("a2", Nd4j.createFromArray(new float[][]{{0.75f, -1.5f, 0.25f}}));
        SDVariable b2 = sd.constant("b2", Nd4j.createFromArray(new float[][]{{0.5f}, {1.25f}}));
        SDVariable magnitude = sd.constant("magnitude", Nd4j.createFromArray(new float[]{1.5f, 0.75f}));
        SDVariable lokrC = sd.constant("lokrC", Nd4j.createFromArray(new float[][]{{1.5f}, {-0.5f}}));
        SDVariable lokrB = sd.constant("lokrB", Nd4j.createFromArray(new float[][]{{0.5f}}));

        SDVariable lora = new LoraMatMul(sd, activation, weight, a, b, 1.0).outputVariable();
        assertEquals(DataType.FLOAT, lora.dataType(), "lora_matmul");
        assertArrayEquals(new double[]{3.75, 3.125, 10.125, 8.375}, held(lora.eval()), 1e-6, "lora_matmul");

        SDVariable dora = new DoraMatMul(sd, activation, weight, a, b, magnitude, 1.0).outputVariable();
        assertEquals(DataType.FLOAT, dora.dataType(), "dora_matmul");
        assertArrayEquals(new double[]{3.844609498977661, 0.9643958806991577, 10.38044548034668, 2.584581136703491},
                held(dora.eval()), 1e-5, "dora_matmul");

        SDVariable loha = new LohaMatMul(sd, activation, weight, a, b, a2, b2, 1.0).outputVariable();
        assertEquals(DataType.FLOAT, loha.dataType(), "loha_matmul");
        assertArrayEquals(new double[]{3.9375, 3.34375, 8.90625, 9.203125}, held(loha.eval()), 1e-6, "loha_matmul");

        SDVariable lokr = new LokrMatMul(sd, activation, weight, lokrC, a, lokrB, 1.0, 2, 1).outputVariable();
        assertEquals(DataType.FLOAT, lokr.dataType(), "lokr_matmul");
        assertArrayEquals(new double[]{4.125, 3.0, 9.9375, 8.4375}, held(lokr.eval()), 1e-6, "lokr_matmul");
    }

    private static final DataType[] FLOATING = {DataType.HALF, DataType.BFLOAT16, DataType.FLOAT, DataType.DOUBLE};

    /** The type-promotion join of the floating types among {@code types}; the default floating type when none is. */
    private static DataType joinOfFloating(DataType... types) {
        DataType joined = null;
        for (DataType type : types) {
            if (type.isFPType())
                joined = joined == null ? type : joined.resultType(type);
        }
        return joined == null ? Nd4j.defaultFloatingPointType() : joined;
    }

    /** {@code keyed} when it is floating; otherwise {@link #joinOfFloating} of {@code others}. */
    private static DataType keyedOrJoinOfFloating(DataType keyed, DataType... others) {
        return keyed.isFPType() ? keyed : joinOfFloating(others);
    }

    /** Relative error a computation carried out in {@code type} may differ from the same one in DOUBLE by. */
    private static double tolerance(DataType type) {
        switch (type) {
            case BFLOAT16:
                return 5e-2;
            case HALF:
                return 5e-3;
            case FLOAT:
                return 1e-5;
            default:
                return 1e-9;
        }
    }

    /**
     * An adapter product whose activation, base weight and adapter factors (every input after the weight) each have
     * their own type. The output has the join of the floating input types and the values the same inputs give when
     * all of them are passed in DOUBLE.
     */
    private static void checkMixedAdapterProduct(List<String> failures, String name,
                                                 Function<INDArray[], DynamicCustomOp> product, INDArray[] inputs,
                                                 DataType activationType, DataType weightType, DataType factorType) {
        String what = name + " of a " + activationType + " activation, " + weightType + " weight, " + factorType
                + " factors";
        INDArray[] typed = new INDArray[inputs.length];
        INDArray[] before = new INDArray[inputs.length];
        INDArray[] reference = new INDArray[inputs.length];
        for (int i = 0; i < inputs.length; i++) {
            typed[i] = inputs[i].castTo(i == 0 ? activationType : i == 1 ? weightType : factorType);
            before[i] = typed[i].dup();
            reference[i] = typed[i].castTo(DataType.DOUBLE);
        }
        DataType expectedType = joinOfFloating(activationType, weightType, factorType);
        try {
            double[] expected = held(exec(product.apply(reference))[0]);
            INDArray out = exec(product.apply(typed))[0];
            for (int i = 0; i < inputs.length; i++)
                checkUnchanged(failures, what, before[i], typed[i]);
            if (out.dataType() != expectedType)
                failures.add(what + ": output type " + out.dataType() + " vs " + expectedType);
            double[] values = held(out);
            for (int i = 0; i < expected.length; i++) {
                if (!(Math.abs(values[i] - expected[i]) <= tolerance(expectedType) * Math.max(1, Math.abs(expected[i])))) {
                    failures.add(what + ": " + Arrays.toString(values) + " vs " + Arrays.toString(expected));
                    break;
                }
            }
        } catch (RuntimeException e) {
            failures.add(what + ": " + e);
        }
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void adapterProductsOfInputsOfDifferentTypes(Nd4jBackend backend) {
        // whole numbers, so that every type holds them exactly
        INDArray activation = Nd4j.createFromArray(new double[][]{{1, 2, 3}, {4, 5, 6}});
        INDArray weight = Nd4j.createFromArray(new double[][]{{1, 0, 2}, {3, 1, 0}});
        INDArray a = Nd4j.createFromArray(new double[][]{{1, 2, 0}});
        INDArray b = Nd4j.createFromArray(new double[][]{{1}, {2}});
        INDArray a2 = Nd4j.createFromArray(new double[][]{{0, 1, 1}});
        INDArray b2 = Nd4j.createFromArray(new double[][]{{2}, {1}});
        INDArray magnitude = Nd4j.createFromArray(new double[]{2, 3});
        INDArray lokrC = Nd4j.createFromArray(new double[][]{{1}, {2}});
        INDArray lokrB = Nd4j.createFromArray(new double[][]{{2}});
        List<DataType[]> triples = new ArrayList<>();
        // floating inputs of different types: the join, no input narrowed
        for (DataType activationType : FLOATING)
            for (DataType weightType : FLOATING)
                for (DataType factorType : FLOATING)
                    triples.add(new DataType[]{activationType, weightType, factorType});
        for (DataType dtype : NON_FLOATING) {
            // no floating input at all: the default floating type
            triples.add(new DataType[]{dtype, dtype, dtype});
            // a non-floating weight and factors under a floating activation, and the reverse
            triples.add(new DataType[]{DataType.FLOAT, dtype, dtype});
            triples.add(new DataType[]{dtype, DataType.DOUBLE, DataType.HALF});
        }
        List<String> failures = new ArrayList<>();
        for (DataType[] types : triples) {
            checkMixedAdapterProduct(failures, "lora_matmul", in -> new LoraMatMul(in[0], in[1], in[2], in[3], 0.5,
                    true), new INDArray[]{activation, weight, a, b}, types[0], types[1], types[2]);
            checkMixedAdapterProduct(failures, "dora_matmul", in -> new DoraMatMul(in[0], in[1], in[2], in[3], in[4],
                    0.5), new INDArray[]{activation, weight, a, b, magnitude}, types[0], types[1], types[2]);
            checkMixedAdapterProduct(failures, "loha_matmul", in -> new LohaMatMul(in[0], in[1], in[2], in[3], in[4],
                    in[5], 0.5, true), new INDArray[]{activation, weight, a, b, a2, b2}, types[0], types[1], types[2]);
            checkMixedAdapterProduct(failures, "lokr_matmul", in -> new LokrMatMul(in[0], in[1], in[2], in[3], in[4],
                    2, 1, 0.5, true), new INDArray[]{activation, weight, lokrC, a, lokrB}, types[0], types[1],
                    types[2]);
        }
        assertTrue(failures.isEmpty(), failures.size() + " failures:\n" + String.join("\n", failures));
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void l2LossOfANonFloatingInput(Nd4jBackend backend) {
        DataType floating = Nd4j.defaultFloatingPointType();
        INDArray values = Nd4j.createFromArray(new double[][]{{1, 0, 2}, {4, 3, 1}});
        List<String> failures = new ArrayList<>();
        for (DataType dtype : NON_FLOATING) {
            INDArray x = values.castTo(dtype);
            INDArray before = x.dup();
            double expected = 0;
            for (double value : held(x))
                expected += value * value / 2;
            for (boolean javaShapes : new boolean[]{false, true}) {
                String what = "l2_loss (" + (javaShapes ? "L2Loss" : "by name") + ") of " + describe(x);
                try {
                    INDArray out = exec(javaShapes ? new L2Loss(x) : DynamicCustomOp.builder("l2_loss").addInputs(x)
                            .build())[0];
                    checkUnchanged(failures, what, before, x);
                    checkValues(failures, what, out, floating, new double[]{expected});
                } catch (RuntimeException e) {
                    failures.add(what + ": " + e);
                }
            }
        }
        assertTrue(failures.isEmpty(), failures.size() + " failures:\n" + String.join("\n", failures));

        SameDiff sd = SameDiff.create();
        SDVariable loss = new L2Loss(sd, sd.constant("ints", Nd4j.createFromArray(new int[]{1, 2, 4})))
                .outputVariable();
        assertEquals(floating, loss.dataType(), "l2_loss of INT");
        assertArrayEquals(new double[]{10.5}, held(loss.eval()), 1e-6, "l2_loss of INT");
    }

    /** Every pair of floating types, and each non-floating type with itself and with floating types. */
    private static List<DataType[]> typePairs() {
        List<DataType[]> pairs = new ArrayList<>();
        for (DataType first : FLOATING)
            for (DataType second : FLOATING)
                pairs.add(new DataType[]{first, second});
        for (DataType type : NON_FLOATING) {
            pairs.add(new DataType[]{type, type});
            pairs.add(new DataType[]{DataType.FLOAT, type});
            pairs.add(new DataType[]{type, DataType.DOUBLE});
            pairs.add(new DataType[]{type, DataType.HALF});
        }
        return pairs;
    }

    /**
     * A convolution product whose value inputs ({@code valueInputs} of {@code inputs}) have {@code types}. The output
     * has the join of the value-input types (the default floating type for BOOL) and the values the same inputs give
     * when all of them are passed in DOUBLE, which are {@code wholeNumberValues} when every type holds the inputs'
     * values. No input changes.
     */
    private static void checkConvolutionProduct(List<String> failures, String name,
                                                Function<INDArray[], DynamicCustomOp> product, INDArray[] inputs,
                                                int[] valueInputs, DataType[] types, double[] wholeNumberValues) {
        String what = name + " of value inputs " + Arrays.toString(types);
        INDArray[] typed = inputs.clone();
        INDArray[] reference = inputs.clone();
        boolean holdsTheValues = true;
        for (int i = 0; i < valueInputs.length; i++) {
            typed[valueInputs[i]] = inputs[valueInputs[i]].castTo(types[i]);
            reference[valueInputs[i]] = typed[valueInputs[i]].castTo(DataType.DOUBLE);
            holdsTheValues &= types[i] != DataType.BOOL;
        }
        INDArray[] before = new INDArray[typed.length];
        for (int i = 0; i < typed.length; i++)
            before[i] = typed[i].dup();
        // the join of the first two value inputs' types (a bias has the weights' type): a floating or integer join is
        // the output type, in which the product is exact; any other (BOOL) is computed in the default floating type
        DataType joined = types[0].resultType(types[1]);
        DataType expectedType = joined.isFPType() || joined.isIntType() ? joined : Nd4j.defaultFloatingPointType();
        try {
            double[] expected = held(exec(product.apply(reference))[0]);
            if (holdsTheValues && !Arrays.equals(wholeNumberValues, expected))
                failures.add(what + ": in DOUBLE " + Arrays.toString(expected) + " vs "
                        + Arrays.toString(wholeNumberValues));
            INDArray out = exec(product.apply(typed))[0];
            for (int i = 0; i < typed.length; i++)
                checkUnchanged(failures, what, before[i], typed[i]);
            if (out.dataType() != expectedType)
                failures.add(what + ": output type " + out.dataType() + " vs " + expectedType);
            double[] values = held(out);
            double tolerance = tolerance(out.dataType());
            boolean same = values.length == expected.length;
            for (int i = 0; same && i < expected.length; i++)
                same = Math.abs(values[i] - expected[i]) <= tolerance * Math.max(1, Math.abs(expected[i]));
            if (!same)
                failures.add(what + ": " + Arrays.toString(values) + " vs " + Arrays.toString(expected));
        } catch (RuntimeException e) {
            failures.add(what + ": " + e);
        }
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void convolutionProductsOfInputsOfDifferentTypes(Nd4jBackend backend) {
        // 1x1 kernels (channels last): every output pixel is the product of one input pixel and the weights
        INDArray image = Nd4j.createFromArray(new double[]{1, 2, 3, 4, 5, 6, 7, 8}).reshape(1, 2, 2, 2);
        INDArray weights = Nd4j.createFromArray(new double[]{1, 0, 2, 3, 1, 0}).reshape(1, 1, 2, 3);
        INDArray bias = Nd4j.createFromArray(new double[]{1, 2, 3});
        INDArray gradient = Nd4j.createFromArray(new double[]{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12})
                .reshape(1, 2, 2, 3);
        INDArray imageShape = Nd4j.createFromArray(new int[]{1, 2, 2, 2});
        // the same weights as conv3d's [kD, kH, kW, iC, oC] and the same four pixels as a volume [bS, 2, 2, 1, C]: the
        // width (1), the input channels (2) and the output channels (3) all differ, so none can stand in for another
        INDArray volumeWeights = weights.reshape(1, 1, 1, 2, 3);
        INDArray volumeGradient = gradient.reshape(1, 2, 2, 1, 3);
        INDArray volumeShape = Nd4j.createFromArray(new int[]{1, 2, 2, 1, 2});
        double[] convolved = {7, 2, 2, 15, 4, 6, 23, 6, 10, 31, 8, 14};
        double[] convolvedWithBias = {8, 4, 5, 16, 6, 9, 24, 8, 13, 32, 10, 17};
        double[] inputGradient = {7, 5, 16, 17, 25, 29, 34, 41};

        List<String> failures = new ArrayList<>();
        for (DataType[] pair : typePairs()) {
            checkConvolutionProduct(failures, "pointwise_conv2d",
                    in -> DynamicCustomOp.builder("pointwise_conv2d").addInputs(in).addIntegerArguments(1, 0).build(),
                    new INDArray[]{image, weights}, new int[]{0, 1}, pair, convolved);
            checkConvolutionProduct(failures, "pointwise_conv2d with a bias",
                    in -> DynamicCustomOp.builder("pointwise_conv2d").addInputs(in).addIntegerArguments(1, 0).build(),
                    new INDArray[]{image, weights, bias}, new int[]{0, 1, 2},
                    new DataType[]{pair[0], pair[1], pair[1]}, convolvedWithBias);
            checkConvolutionProduct(failures, "deconv2d_tf",
                    in -> DynamicCustomOp.builder("deconv2d_tf").addInputs(in)
                            .addIntegerArguments(1, 1, 1, 1, 0, 0, 1, 1, 0, 1, 0).build(),
                    new INDArray[]{imageShape, weights, gradient}, new int[]{1, 2}, pair, inputGradient);
            checkConvolutionProduct(failures, "deconv3d_tf",
                    in -> DynamicCustomOp.builder("deconv3d_tf").addInputs(in)
                            .addIntegerArguments(1, 1, 1, 1, 1, 1, 0, 0, 0, 1, 1, 1, 0, 1, 0).build(),
                    new INDArray[]{volumeShape, volumeWeights, volumeGradient}, new int[]{1, 2}, pair, inputGradient);
        }
        assertTrue(failures.isEmpty(), failures.size() + " failures:\n" + String.join("\n", failures));

        // the output type Java computes for a graph: INT gradient, HALF weights
        SameDiff sd = SameDiff.create();
        SDVariable halfWeights = sd.constant("weights", weights.castTo(DataType.HALF));
        SDVariable intGradient = sd.constant("gradient", gradient.castTo(DataType.INT32));
        SDVariable gradient2d = DeConv2DTF.sameDiffBuilder().sameDiff(sd)
                .inputs(new SDVariable[]{sd.constant("shape", imageShape), halfWeights, intGradient})
                .config(DeConv2DConfig.builder().kH(1).kW(1).sH(1).sW(1).pH(0).pW(0).dH(1).dW(1).isSameMode(false)
                        .dataFormat(DeConv2DConfig.NHWC).build())
                .build().outputVariable();
        assertEquals(DataType.HALF, gradient2d.dataType(), "deconv2d_tf");
        assertArrayEquals(inputGradient, held(gradient2d.eval()), 1e-6, "deconv2d_tf");

        SDVariable gradient3d = new DeConv3DTF(sd, sd.constant("volumeShape", volumeShape),
                sd.constant("volumeWeights", volumeWeights.castTo(DataType.HALF)),
                sd.constant("volumeGradient", volumeGradient.castTo(DataType.INT32)),
                DeConv3DConfig.builder().kD(1).kH(1).kW(1).sD(1).sH(1).sW(1).pD(0).pH(0).pW(0).dD(1).dH(1).dW(1)
                        .isSameMode(false).dataFormat(DeConv3DConfig.NDHWC).build()).outputVariable();
        assertEquals(DataType.HALF, gradient3d.dataType(), "deconv3d_tf");
        assertArrayEquals(inputGradient, held(gradient3d.eval()), 1e-6, "deconv3d_tf");
    }

    /**
     * {@code op} over {@code typed}: every output has {@code expectedType} and the values the same inputs give when
     * all of them are passed in DOUBLE. No input changes.
     */
    private static void checkAgainstDouble(List<String> failures, String what,
                                           Function<INDArray[], DynamicCustomOp> op, INDArray[] typed,
                                           DataType expectedType) {
        INDArray[] before = new INDArray[typed.length];
        INDArray[] reference = new INDArray[typed.length];
        for (int i = 0; i < typed.length; i++) {
            before[i] = typed[i].dup();
            reference[i] = typed[i].castTo(DataType.DOUBLE);
        }
        try {
            INDArray[] expected = exec(op.apply(reference));
            INDArray[] out = exec(op.apply(typed));
            for (int i = 0; i < typed.length; i++)
                checkUnchanged(failures, what, before[i], typed[i]);
            if (out.length != expected.length) {
                failures.add(what + ": " + out.length + " outputs vs " + expected.length);
                return;
            }
            for (int k = 0; k < out.length; k++) {
                if (out[k].dataType() != expectedType)
                    failures.add(what + ": output " + k + " type " + out[k].dataType() + " vs " + expectedType);
                double[] values = held(out[k]);
                double[] wanted = held(expected[k]);
                double tolerance = tolerance(out[k].dataType());
                boolean same = values.length == wanted.length;
                for (int i = 0; same && i < wanted.length; i++)
                    same = Math.abs(values[i] - wanted[i]) <= tolerance * Math.max(1, Math.abs(wanted[i]));
                if (!same)
                    failures.add(what + ": output " + k + " " + Arrays.toString(values) + " vs "
                            + Arrays.toString(wanted));
            }
        } catch (RuntimeException e) {
            String message = String.valueOf(e.getMessage()).replace('\n', ' ');
            failures.add(what + ": " + e.getClass().getSimpleName() + " "
                    + message.substring(0, Math.min(200, message.length())));
        }
    }

    /** {@code start, start + step, ...} in C order over {@code shape}, held as DOUBLE. */
    private static INDArray ramp(double start, double step, long... shape) {
        int length = 1;
        for (long extent : shape)
            length *= (int) extent;
        double[] values = new double[length];
        for (int i = 0; i < length; i++)
            values[i] = start + step * i;
        return Nd4j.createFromArray(values).reshape(shape);
    }

    /**
     * The gradient convolutions of a non-floating data input beside floating weights and a floating upstream
     * gradient: every gradient has the upstream gradient's type and the values the same data gives when it is held in
     * a floating type. The data's columns and the gradient's columns are arrays of their own types: the input
     * gradients of conv1d_bp, conv2d_bp, conv3dnew_bp and depthwise_conv2d_bp fold the product of the weights and the
     * upstream gradient, and the weight gradients of deconv2d_bp and deconv3d_bp read the upstream gradient's
     * columns. sconv2d_bp with pointwise weights holds two products of its own (the depthwise result and its
     * gradient), neither in the data's type. The forward deconv3d is the product of the data and the weights.
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void convolutionGradientsOfANonFloatingDataInput(Nd4jBackend backend) {
        List<String> failures = new ArrayList<>();
        // channels-first layouts, a kernel of 2 along the first spatial axis, stride 1, no padding
        long[] oneD = {2, 1, 0, 1, 0, 0, 0};
        long[] twoD = {2, 1, 1, 1, 0, 0, 1, 1, 0, 0, 0};
        long[] threeD = {2, 1, 1, 1, 1, 1, 0, 0, 0, 1, 1, 1, 0, 0, 0};
        INDArray kernel1d = ramp(0.6, -2.0, 2, 1, 1).castTo(DataType.FLOAT);
        INDArray kernel2d = ramp(0.6, -2.0, 2, 1, 1, 1).castTo(DataType.FLOAT);
        INDArray kernel3d = ramp(0.6, -2.0, 2, 1, 1, 1, 1).castTo(DataType.FLOAT);
        for (DataType type : NON_FLOATING) {
            checkAgainstDouble(failures, "conv1d_bp of " + type + " data",
                    in -> DynamicCustomOp.builder("conv1d_bp").addInputs(in).addIntegerArguments(oneD).build(),
                    new INDArray[]{ramp(0, 1, 1, 1, 4).castTo(type), kernel1d,
                            ramp(0.3, 0.45, 1, 1, 3).castTo(DataType.FLOAT)}, DataType.FLOAT);
            checkAgainstDouble(failures, "conv2d_bp of " + type + " data",
                    in -> DynamicCustomOp.builder("conv2d_bp").addInputs(in).addIntegerArguments(twoD).build(),
                    new INDArray[]{ramp(0, 1, 1, 1, 3, 2).castTo(type), kernel2d,
                            ramp(0.3, 0.45, 1, 1, 2, 2).castTo(DataType.FLOAT)}, DataType.FLOAT);
            // input, upstream gradient, depthwise weights, pointwise weights [1, 1, iC * mC, oC]
            checkAgainstDouble(failures, "sconv2d_bp of " + type + " data",
                    in -> DynamicCustomOp.builder("sconv2d_bp").addInputs(in).addIntegerArguments(twoD).build(),
                    new INDArray[]{ramp(0, 1, 1, 1, 3, 2).castTo(type),
                            ramp(0.3, 0.45, 1, 1, 2, 2).castTo(DataType.FLOAT), kernel2d,
                            ramp(1.5, 0, 1, 1, 1, 1).castTo(DataType.FLOAT)}, DataType.FLOAT);
            checkAgainstDouble(failures, "deconv3d of " + type + " data",
                    in -> DynamicCustomOp.builder("deconv3d").addInputs(in).addIntegerArguments(threeD).build(),
                    new INDArray[]{ramp(0, 1, 1, 1, 2, 2, 2).castTo(type), kernel3d}, DataType.FLOAT);
            checkAgainstDouble(failures, "depthwise_conv2d_bp of " + type + " data",
                    in -> DynamicCustomOp.builder("depthwise_conv2d_bp").addInputs(in).addIntegerArguments(twoD)
                            .build(),
                    new INDArray[]{ramp(0, 1, 1, 1, 3, 2).castTo(type), kernel2d,
                            ramp(0.3, 0.45, 1, 1, 2, 2).castTo(DataType.FLOAT)}, DataType.FLOAT);
            checkAgainstDouble(failures, "deconv2d_bp of " + type + " data",
                    in -> DynamicCustomOp.builder("deconv2d_bp").addInputs(in).addIntegerArguments(twoD).build(),
                    new INDArray[]{ramp(0, 1, 1, 1, 2, 2).castTo(type), kernel2d,
                            ramp(0.3, 0.45, 1, 1, 3, 2).castTo(DataType.FLOAT)}, DataType.FLOAT);
            checkAgainstDouble(failures, "conv3dnew_bp of " + type + " data",
                    in -> DynamicCustomOp.builder("conv3dnew_bp").addInputs(in).addIntegerArguments(threeD).build(),
                    new INDArray[]{ramp(0, 1, 1, 1, 3, 2, 2).castTo(type), kernel3d,
                            ramp(0.3, 0.45, 1, 1, 2, 2, 2).castTo(DataType.FLOAT)}, DataType.FLOAT);
            checkAgainstDouble(failures, "deconv3d_bp of " + type + " data",
                    in -> DynamicCustomOp.builder("deconv3d_bp").addInputs(in).addIntegerArguments(threeD).build(),
                    new INDArray[]{ramp(0, 1, 1, 1, 2, 2, 2).castTo(type), kernel3d,
                            ramp(0.3, 0.45, 1, 1, 3, 2, 2).castTo(DataType.FLOAT)}, DataType.FLOAT);
        }
        assertTrue(failures.isEmpty(), failures.size() + " failures:\n" + String.join("\n", failures));
    }

    /**
     * The SameDiff convolutions of a non-floating data input beside trainable floating weights: the type the graph
     * declares for the output is the joined type of the data and the weights, which is the type the execution
     * returns, so the weights stay differentiable; the output and the weight gradient have the values the same data
     * gives when it is held in the weights' type. The graph API takes numeric data, so BOOL is not a case here.
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void convolutionsOfANonFloatingDataInputInAGraph(Nd4jBackend backend) {
        // channels-first layouts, a kernel of 2 along the first spatial axis, stride 1, no padding
        Map<String, long[]> dataShapes = new LinkedHashMap<>();
        Map<String, BiFunction<SameDiff, SDVariable, SDVariable>> nodes = new LinkedHashMap<>();
        dataShapes.put("conv1d", new long[]{1, 1, 4});
        nodes.put("conv1d", (sd, data) -> sd.cnn().conv1d("out", data, floatWeights(sd, 2, 1, 1),
                Conv1DConfig.builder().k(2).paddingMode(PaddingMode.VALID).build()));
        dataShapes.put("conv2d", new long[]{1, 1, 3, 2});
        nodes.put("conv2d", (sd, data) -> sd.cnn().conv2d("out", data, floatWeights(sd, 2, 1, 1, 1),
                Conv2DConfig.builder().kH(2).kW(1).build()));
        dataShapes.put("conv3d", new long[]{1, 1, 3, 2, 2});
        nodes.put("conv3d", (sd, data) -> sd.cnn().conv3d("out", data, floatWeights(sd, 2, 1, 1, 1, 1),
                Conv3DConfig.builder().kD(2).kH(1).kW(1).paddingMode(PaddingMode.VALID)
                        .dataFormat(Conv3DConfig.NCDHW).build()));
        dataShapes.put("depthWiseConv2d", new long[]{1, 1, 3, 2});
        nodes.put("depthWiseConv2d", (sd, data) -> sd.cnn().depthWiseConv2d("out", data,
                floatWeights(sd, 2, 1, 1, 1), Conv2DConfig.builder().kH(2).kW(1).build()));
        dataShapes.put("separableConv2d", new long[]{1, 1, 3, 2});
        nodes.put("separableConv2d", (sd, data) -> sd.cnn().separableConv2d("out", data,
                floatWeights(sd, 2, 1, 1, 1),
                sd.constant("pointWeights", ramp(1.5, 0, 1, 1, 1, 1).castTo(DataType.FLOAT)),
                Conv2DConfig.builder().kH(2).kW(1).build()));
        dataShapes.put("deconv2d", new long[]{1, 1, 2, 2});
        nodes.put("deconv2d", (sd, data) -> sd.cnn().deconv2d("out", data, floatWeights(sd, 2, 1, 1, 1),
                DeConv2DConfig.builder().kH(2).kW(1).build()));
        dataShapes.put("deconv3d", new long[]{1, 1, 2, 2, 2});
        nodes.put("deconv3d", (sd, data) -> sd.cnn().deconv3d("out", data, floatWeights(sd, 2, 1, 1, 1, 1),
                DeConv3DConfig.builder().kD(2).kH(1).kW(1).build()));

        List<String> failures = new ArrayList<>();
        for (Map.Entry<String, BiFunction<SameDiff, SDVariable, SDVariable>> node : nodes.entrySet()) {
            INDArray data = ramp(0, 1, dataShapes.get(node.getKey()));
            double[][] wanted = graphConvolution(failures, node.getKey() + " of FLOAT data", node.getValue(),
                    data.castTo(DataType.FLOAT));
            if (wanted == null)
                continue;
            for (DataType type : NON_FLOATING) {
                if (type == DataType.BOOL)
                    continue;
                String what = node.getKey() + " of " + type + " data";
                double[][] got = graphConvolution(failures, what, node.getValue(), data.castTo(type));
                if (got == null)
                    continue;
                String[] parts = {"output", "weight gradient"};
                for (int part = 0; part < parts.length; part++) {
                    boolean same = got[part].length == wanted[part].length;
                    for (int i = 0; same && i < wanted[part].length; i++)
                        same = Math.abs(got[part][i] - wanted[part][i])
                                <= tolerance(DataType.FLOAT) * Math.max(1, Math.abs(wanted[part][i]));
                    if (!same)
                        failures.add(what + ": " + parts[part] + " " + Arrays.toString(got[part]) + " vs "
                                + Arrays.toString(wanted[part]));
                }
            }
        }
        assertTrue(failures.isEmpty(), failures.size() + " failures:\n" + String.join("\n", failures));
    }

    /** Trainable FLOAT weights named "w". */
    private static SDVariable floatWeights(SameDiff sd, long... shape) {
        return sd.var("w", ramp(0.6, -2.0, shape).castTo(DataType.FLOAT));
    }

    /**
     * One graph of {@code node} over {@code data} and the weights "w": the declared output type is FLOAT and is the
     * executed one, and so is the declared type of every output of the gradient ops. Returns the output and the
     * gradient of the output's sum for the weights, or null when the graph throws (recorded as a failure).
     */
    private static double[][] graphConvolution(List<String> failures, String what,
                                               BiFunction<SameDiff, SDVariable, SDVariable> node, INDArray data) {
        try {
            SameDiff sd = SameDiff.create();
            SDVariable out = node.apply(sd, sd.constant("data", data));
            out.sum().rename("loss");
            sd.setLossVariables("loss");
            if (out.dataType() != DataType.FLOAT)
                failures.add(what + ": declared type " + out.dataType() + " vs FLOAT");
            INDArray value = out.eval();
            if (value.dataType() != out.dataType())
                failures.add(what + ": executed type " + value.dataType() + " vs declared " + out.dataType());
            INDArray weightGradient = sd.calculateGradients(null, "w").get("w");
            if (weightGradient.dataType() != DataType.FLOAT)
                failures.add(what + ": weight gradient type " + weightGradient.dataType() + " vs FLOAT");
            // every output of the gradient ops, the data's gradient included, is declared the type it executes as
            SameDiff gradient = sd.getFunction("grad");
            for (SameDiffOp op : gradient.getOps().values()) {
                if (!op.getOp().opName().endsWith("_bp"))
                    continue;
                List<String> outputs = op.getOutputsOfOp();
                for (int i = 0; i < outputs.size(); i++) {
                    DataType declared = gradient.getVariable(outputs.get(i)).dataType();
                    DataType executed = gradient.output(Collections.<String, INDArray>emptyMap(), outputs.get(i))
                            .get(outputs.get(i)).dataType();
                    if (declared != executed)
                        failures.add(what + ": " + op.getOp().opName() + " output " + i + " declared " + declared
                                + " vs executed " + executed);
                }
            }
            return new double[][]{held(value), held(weightGradient)};
        } catch (RuntimeException e) {
            String message = String.valueOf(e.getMessage()).replace('\n', ' ');
            failures.add(what + ": " + e.getClass().getSimpleName() + " "
                    + message.substring(0, Math.min(200, message.length())));
            return null;
        }
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void normalizationOpsOfInputsOfDifferentTypes(Nd4jBackend backend) {
        List<DataType> all = new ArrayList<>(Arrays.asList(NON_FLOATING));
        all.addAll(Arrays.asList(FLOATING));
        List<String> failures = new ArrayList<>();

        // [H, W, C] = [2, 2, 2] with channel means 4 and 5: (x - mean) * factor + mean
        INDArray image = Nd4j.createFromArray(new double[]{1, 2, 3, 4, 5, 6, 7, 8}).reshape(2, 2, 2);
        Function<INDArray[], DynamicCustomOp> contrastByArgument = in -> DynamicCustomOp.builder("adjust_contrast")
                .addInputs(in).addFloatingPointArguments(2.5).build();
        Function<INDArray[], DynamicCustomOp> contrastByInput = in -> DynamicCustomOp.builder("adjust_contrast")
                .addInputs(in).build();
        assertArrayEquals(new double[]{-3.5, -2.5, 1.5, 2.5, 6.5, 7.5, 11.5, 12.5},
                held(exec(contrastByArgument.apply(new INDArray[]{image}))[0]), 1e-12, "adjust_contrast");
        // a floating image keeps its type; a non-floating image takes the type of a floating factor input
        for (DataType type : all) {
            checkAgainstDouble(failures, "adjust_contrast of " + type, contrastByArgument,
                    new INDArray[]{image.castTo(type)}, joinOfFloating(type));
            for (DataType factorType : new DataType[]{DataType.FLOAT, DataType.DOUBLE, DataType.HALF, DataType.INT32})
                checkAgainstDouble(failures, "adjust_contrast of " + type + " by a " + factorType + " factor",
                        contrastByInput, new INDArray[]{image.castTo(type), Nd4j.scalar(2.5).castTo(factorType)},
                        keyedOrJoinOfFloating(type, factorType));
        }
        // 2.5 + 2^-30 is a DOUBLE factor FLOAT cannot hold: beside an INT image the contrast keeps it
        double fineFactor = 2.5 + 1.0 / (1L << 30);
        INDArray fineContrast = exec(contrastByInput.apply(
                new INDArray[]{image.castTo(DataType.INT32), Nd4j.scalar(fineFactor)}))[0];
        assertEquals(DataType.DOUBLE, fineContrast.dataType(), "adjust_contrast of INT by a DOUBLE factor");
        assertEquals((1 - 4) * fineFactor + 4, held(fineContrast)[0], 1e-14,
                "adjust_contrast of INT by a DOUBLE factor");

        // the gradient has a floating input's own type; beside a non-floating input, the incoming gradient's
        INDArray logits = Nd4j.createFromArray(new double[][]{{1, 2, 3}, {1, 1, 1}});
        INDArray incoming = Nd4j.createFromArray(new double[][]{{1, 0, 0}, {0, 1, 0}});
        INDArray unread = Nd4j.zeros(DataType.FLOAT, 2, 3);
        Function<INDArray[], DynamicCustomOp> logSoftmaxBp = in -> DynamicCustomOp.builder("log_softmax_bp")
                .addInputs(in).build();
        assertArrayEquals(new double[]{0.9099694268296196, -0.24472847105479764, -0.6652409557748218,
                        -1.0 / 3, 2.0 / 3, -1.0 / 3},
                held(exec(logSoftmaxBp.apply(new INDArray[]{logits, incoming, unread}))[0]), 1e-12, "log_softmax_bp");
        for (DataType type : all)
            for (DataType incomingType : FLOATING)
                checkAgainstDouble(failures, "log_softmax_bp of " + type + " with a " + incomingType + " gradient",
                        logSoftmaxBp, new INDArray[]{logits.castTo(type), incoming.castTo(incomingType), unread},
                        keyedOrJoinOfFloating(type, incomingType));

        // [input, mean, variance, gamma, beta, dL/dOut]: every gradient has a floating input's own type; beside a
        // non-floating input, the join of the other floating inputs
        INDArray[] batchNorm = {Nd4j.createFromArray(new double[][]{{1, 2, 3}, {5, 4, 9}}),
                Nd4j.createFromArray(new double[]{3, 3, 6}), Nd4j.createFromArray(new double[]{4, 1, 9}),
                Nd4j.createFromArray(new double[]{2, 1, 3}), Nd4j.createFromArray(new double[]{1, 0, 2}),
                Nd4j.createFromArray(new double[][]{{1, 2, 1}, {3, 1, 2}})};
        Function<INDArray[], DynamicCustomOp> batchNormBp = in -> DynamicCustomOp.builder("batchnorm_bp")
                .addInputs(in).addIntegerArguments(1, 1, 1).addFloatingPointArguments(1e-5).build();
        INDArray[] inDouble = exec(batchNormBp.apply(batchNorm));
        assertArrayEquals(new double[]{1.9999975000046877, -0.9999950000374996, 0.9999994444449074},
                held(inDouble[3]), 1e-12, "batchnorm_bp dL/dGamma");
        assertArrayEquals(new double[]{4, 3, 3}, held(inDouble[4]), 1e-12, "batchnorm_bp dL/dBeta");
        List<DataType[]> mixes = new ArrayList<>();
        for (DataType type : all)
            mixes.add(new DataType[]{type, DataType.FLOAT, DataType.FLOAT, DataType.FLOAT, DataType.FLOAT,
                    DataType.FLOAT});
        for (DataType type : FLOATING)
            mixes.add(new DataType[]{type, type, type, type, type, type});
        mixes.add(new DataType[]{DataType.FLOAT, DataType.FLOAT, DataType.FLOAT, DataType.FLOAT, DataType.FLOAT,
                DataType.DOUBLE});
        mixes.add(new DataType[]{DataType.FLOAT, DataType.DOUBLE, DataType.DOUBLE, DataType.FLOAT, DataType.FLOAT,
                DataType.FLOAT});
        mixes.add(new DataType[]{DataType.INT32, DataType.INT32, DataType.INT32, DataType.FLOAT, DataType.INT32,
                DataType.INT32});
        mixes.add(new DataType[]{DataType.DOUBLE, DataType.FLOAT, DataType.FLOAT, DataType.HALF, DataType.FLOAT,
                DataType.FLOAT});
        // a non-floating input narrows none of the floating inputs beside it
        mixes.add(new DataType[]{DataType.INT32, DataType.DOUBLE, DataType.DOUBLE, DataType.DOUBLE, DataType.DOUBLE,
                DataType.DOUBLE});
        mixes.add(new DataType[]{DataType.INT64, DataType.FLOAT, DataType.FLOAT, DataType.FLOAT, DataType.FLOAT,
                DataType.DOUBLE});
        mixes.add(new DataType[]{DataType.UINT8, DataType.HALF, DataType.HALF, DataType.INT32, DataType.INT32,
                DataType.HALF});
        // gamma, beta and the incoming gradient may be non-floating beside a floating input
        mixes.add(new DataType[]{DataType.FLOAT, DataType.FLOAT, DataType.FLOAT, DataType.INT32, DataType.INT32,
                DataType.INT32});
        mixes.add(new DataType[]{DataType.INT32, DataType.INT32, DataType.INT32, DataType.INT32, DataType.INT32,
                DataType.INT32});
        for (DataType[] mix : mixes) {
            INDArray[] typed = new INDArray[batchNorm.length];
            for (int i = 0; i < typed.length; i++)
                typed[i] = batchNorm[i].castTo(mix[i]);
            checkAgainstDouble(failures, "batchnorm_bp of " + Arrays.toString(mix), batchNormBp, typed,
                    keyedOrJoinOfFloating(mix[0], mix));
        }
        assertTrue(failures.isEmpty(), failures.size() + " failures:\n" + String.join("\n", failures));
    }

    /**
     * Batch normalization of channels-last values, computed here: {@code [y, mean, variance]}. With {@code mean} and
     * {@code variance} null they are the statistics of each channel of {@code x}, and the variance returned is the
     * unbiased one.
     */
    private static double[][] batchNormalized(double[] x, double[] scale, double[] offset, double[] mean,
                                              double[] variance, double epsilon) {
        int channels = scale.length;
        int perChannel = x.length / channels;
        double[] usedMean = mean;
        double[] usedVariance = variance;
        double[] reportedVariance = variance;
        if (mean == null) {
            usedMean = new double[channels];
            usedVariance = new double[channels];
            reportedVariance = new double[channels];
            for (int i = 0; i < x.length; i++)
                usedMean[i % channels] += x[i] / perChannel;
            for (int i = 0; i < x.length; i++) {
                double centered = x[i] - usedMean[i % channels];
                usedVariance[i % channels] += centered * centered / perChannel;
            }
            for (int c = 0; c < channels; c++)
                reportedVariance[c] = usedVariance[c] * perChannel / Math.max(1, perChannel - 1);
        }
        double[] y = new double[x.length];
        for (int i = 0; i < x.length; i++) {
            int c = i % channels;
            y[i] = (x[i] - usedMean[c]) / Math.sqrt(usedVariance[c] + epsilon) * scale[c] + offset[c];
        }
        return new double[][]{y, usedMean, reportedVariance};
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void fusedBatchNormOfInputsOfDifferentTypes(Nd4jBackend backend) {
        List<DataType> all = new ArrayList<>(Arrays.asList(NON_FLOATING));
        all.addAll(Arrays.asList(FLOATING));
        List<String> failures = new ArrayList<>();

        // NHWC [1, 2, 2, 2], training: the statistics are those of x itself
        double[] pixels = {1, 2, 3, 4, 5, 6, 7, 10};
        double[] scales = {2, 3};
        double[] offsets = {1, 0};
        INDArray x = Nd4j.createFromArray(pixels).reshape(1, 2, 2, 2);
        INDArray scale = Nd4j.createFromArray(scales);
        INDArray offset = Nd4j.createFromArray(offsets);
        Function<INDArray[], DynamicCustomOp> training = in -> DynamicCustomOp.builder("fused_batch_norm")
                .addInputs(in).addIntegerArguments(0, 1).addFloatingPointArguments(0.001).build();
        double[][] wanted = batchNormalized(pixels, scales, offsets, null, null, 0.001);
        INDArray[] inDouble = exec(training.apply(new INDArray[]{x, scale, offset}));
        for (int k = 0; k < 3; k++) {
            assertEquals(DataType.DOUBLE, inDouble[k].dataType(), "fused_batch_norm output " + k);
            assertArrayEquals(wanted[k], held(inDouble[k]), 1e-12, "fused_batch_norm output " + k);
        }

        // channel means that differ only below what a FLOAT holds: DOUBLE statistics are taken in DOUBLE
        double[] fine = {1, 2, 1.000000001, 2.000000002, 1.000000002, 2.000000004, 1.000000003, 2.000000006};
        double[][] wantedFine = batchNormalized(fine, scales, offsets, null, null, 0.001);
        INDArray[] fineOut = exec(training.apply(
                new INDArray[]{Nd4j.createFromArray(fine).reshape(1, 2, 2, 2), scale, offset}));
        assertArrayEquals(wantedFine[1], held(fineOut[1]), 1e-12, "fused_batch_norm mean of DOUBLE values");
        assertArrayEquals(wantedFine[0], held(fineOut[0]), 1e-12, "fused_batch_norm of DOUBLE values");

        DataType[] statisticTypes = {DataType.FLOAT, DataType.DOUBLE, DataType.HALF, DataType.INT32};
        for (DataType type : all)
            for (DataType statisticType : statisticTypes)
                checkAgainstDouble(failures, "fused_batch_norm of " + type + " with " + statisticType
                                + " scale and offset", training,
                        new INDArray[]{x.castTo(type), scale.castTo(statisticType), offset.castTo(statisticType)},
                        joinOfFloating(type, statisticType));

        // NCHW: the same pixels with the channels on axis 1 give the same y, permuted, and the same statistics
        Function<INDArray[], DynamicCustomOp> trainingChannelsFirst = in -> DynamicCustomOp
                .builder("fused_batch_norm").addInputs(in).addIntegerArguments(1, 1)
                .addFloatingPointArguments(0.001).build();
        INDArray channelsFirst = x.permute(0, 3, 1, 2).dup();
        INDArray[] first = exec(trainingChannelsFirst.apply(new INDArray[]{channelsFirst, scale, offset}));
        assertArrayEquals(held(inDouble[0].permute(0, 3, 1, 2)), held(first[0]), 1e-12, "fused_batch_norm NCHW");
        assertArrayEquals(wanted[1], held(first[1]), 1e-12, "fused_batch_norm NCHW mean");
        assertArrayEquals(wanted[2], held(first[2]), 1e-12, "fused_batch_norm NCHW variance");
        for (DataType[] mix : new DataType[][]{{DataType.INT32, DataType.FLOAT}, {DataType.DOUBLE, DataType.HALF},
                {DataType.HALF, DataType.DOUBLE}, {DataType.UINT8, DataType.INT32}})
            checkAgainstDouble(failures, "fused_batch_norm NCHW of " + mix[0] + " with " + mix[1]
                            + " scale and offset", trainingChannelsFirst,
                    new INDArray[]{channelsFirst.castTo(mix[0]), scale.castTo(mix[1]), offset.castTo(mix[1])},
                    joinOfFloating(mix[0], mix[1]));

        // inference: [x, scale, offset, mean, variance] with the statistics supplied
        double[] means = {4, 5};
        double[] variances = {4, 9};
        INDArray[] supplied = {x, scale, offset, Nd4j.createFromArray(means), Nd4j.createFromArray(variances)};
        Function<INDArray[], DynamicCustomOp> inference = in -> DynamicCustomOp.builder("fused_batch_norm")
                .addInputs(in).addIntegerArguments(0, 0).addFloatingPointArguments(0.001).build();
        assertArrayEquals(batchNormalized(pixels, scales, offsets, means, variances, 0.001)[0],
                held(exec(inference.apply(supplied))[0]), 1e-12, "fused_batch_norm inference");
        List<DataType[]> mixes = new ArrayList<>();
        for (DataType type : FLOATING)
            mixes.add(new DataType[]{type, type, type, type, type});
        mixes.add(new DataType[]{DataType.FLOAT, DataType.FLOAT, DataType.FLOAT, DataType.DOUBLE, DataType.DOUBLE});
        mixes.add(new DataType[]{DataType.INT32, DataType.INT32, DataType.INT32, DataType.INT32, DataType.INT32});
        mixes.add(new DataType[]{DataType.HALF, DataType.FLOAT, DataType.FLOAT, DataType.FLOAT, DataType.FLOAT});
        mixes.add(new DataType[]{DataType.DOUBLE, DataType.FLOAT, DataType.FLOAT, DataType.HALF, DataType.HALF});
        mixes.add(new DataType[]{DataType.INT64, DataType.DOUBLE, DataType.DOUBLE, DataType.INT32, DataType.INT32});
        for (DataType[] mix : mixes) {
            INDArray[] typed = new INDArray[supplied.length];
            for (int i = 0; i < typed.length; i++)
                typed[i] = supplied[i].castTo(mix[i]);
            checkAgainstDouble(failures, "fused_batch_norm inference of " + Arrays.toString(mix), inference, typed,
                    joinOfFloating(mix));
        }
        assertTrue(failures.isEmpty(), failures.size() + " failures:\n" + String.join("\n", failures));

        // SameDiff infers the same type for all three outputs
        SameDiff sd = SameDiff.create();
        SDVariable[] outputs = new FusedBatchNorm(sd, sd.constant(x.castTo(DataType.INT32)),
                sd.constant(scale.castTo(DataType.HALF)), sd.constant(offset.castTo(DataType.DOUBLE)), 0, 1)
                .outputVariables();
        for (int k = 0; k < 3; k++) {
            assertEquals(DataType.DOUBLE, outputs[k].dataType(), "fused_batch_norm output " + k);
            assertArrayEquals(wanted[k], held(outputs[k].eval()), 1e-12, "fused_batch_norm output " + k);
        }
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void clipByGlobalNormOfArraysOfDifferentTypes(Nd4jBackend backend) {
        List<DataType> all = new ArrayList<>(Arrays.asList(NON_FLOATING));
        all.addAll(Arrays.asList(FLOATING));
        List<String> failures = new ArrayList<>();

        // global norm = sqrt(9 + 16 + 144) = 13: a clip norm of 6.5 halves every value, one of 20 changes none
        INDArray first = Nd4j.createFromArray(new double[]{3, 4});
        INDArray second = Nd4j.createFromArray(new double[]{0, 12});
        Function<INDArray[], DynamicCustomOp> clipped = in -> DynamicCustomOp.builder("clip_by_global_norm")
                .addInputs(in).addFloatingPointArguments(6.5).build();
        Function<INDArray[], DynamicCustomOp> unclipped = in -> DynamicCustomOp.builder("clip_by_global_norm")
                .addInputs(in).addFloatingPointArguments(20.0).build();
        INDArray[] halved = exec(clipped.apply(new INDArray[]{first, second}));
        assertArrayEquals(new double[]{1.5, 2}, held(halved[0]), 1e-12, "clip_by_global_norm");
        assertArrayEquals(new double[]{0, 6}, held(halved[1]), 1e-12, "clip_by_global_norm");
        assertArrayEquals(new double[]{13}, held(halved[2]), 1e-12, "clip_by_global_norm norm");
        INDArray[] kept = exec(unclipped.apply(new INDArray[]{first, second}));
        assertArrayEquals(new double[]{3, 4}, held(kept[0]), 1e-12, "clip_by_global_norm above the norm");
        assertArrayEquals(new double[]{0, 12}, held(kept[1]), 1e-12, "clip_by_global_norm above the norm");
        assertArrayEquals(new double[]{13}, held(kept[2]), 1e-12, "clip_by_global_norm norm");

        // each array is clipped in its own floating type; the norm has the join of the floating input types
        DataType[] secondTypes = {DataType.FLOAT, DataType.DOUBLE, DataType.HALF, DataType.INT32};
        for (DataType firstType : all) {
            for (DataType secondType : secondTypes) {
                for (Function<INDArray[], DynamicCustomOp> op : Arrays.asList(clipped, unclipped)) {
                    String what = "clip_by_global_norm of " + firstType + " and " + secondType
                            + (op == clipped ? " (clipped)" : " (above the norm)");
                    INDArray[] typed = {first.castTo(firstType), second.castTo(secondType)};
                    INDArray[] before = {typed[0].dup(), typed[1].dup()};
                    DataType[] expectedTypes = {joinOfFloating(firstType), joinOfFloating(secondType),
                            joinOfFloating(firstType, secondType)};
                    try {
                        INDArray[] expected = exec(op.apply(
                                new INDArray[]{typed[0].castTo(DataType.DOUBLE), typed[1].castTo(DataType.DOUBLE)}));
                        INDArray[] out = exec(op.apply(typed));
                        checkUnchanged(failures, what, before[0], typed[0]);
                        checkUnchanged(failures, what, before[1], typed[1]);
                        for (int k = 0; k < 3; k++) {
                            if (out[k].dataType() != expectedTypes[k])
                                failures.add(what + ": output " + k + " type " + out[k].dataType() + " vs "
                                        + expectedTypes[k]);
                            double[] values = held(out[k]);
                            double[] wanted = held(expected[k]);
                            double tolerance = tolerance(out[k].dataType());
                            boolean same = values.length == wanted.length;
                            for (int i = 0; same && i < wanted.length; i++)
                                same = Math.abs(values[i] - wanted[i]) <= tolerance * Math.max(1, Math.abs(wanted[i]));
                            if (!same)
                                failures.add(what + ": output " + k + " " + Arrays.toString(values) + " vs "
                                        + Arrays.toString(wanted));
                        }
                    } catch (RuntimeException e) {
                        String message = String.valueOf(e.getMessage()).replace('\n', ' ');
                        failures.add(what + ": " + e.getClass().getSimpleName() + " "
                                + message.substring(0, Math.min(200, message.length())));
                    }
                }
            }
        }
        assertTrue(failures.isEmpty(), failures.size() + " failures:\n" + String.join("\n", failures));
    }

    /** dL/dx = dL/dz * f'(x), from inputs [x, dL/dz]. */
    private static final String[] ACTIVATION_GRADIENTS = {"relu_bp", "relu6_bp", "sigmoid_bp", "tanh_bp",
            "softplus_bp", "softsign_bp", "hardtanh_bp", "hardsigmoid_bp", "cube_bp", "rationaltanh_bp",
            "rectifiedtanh_bp", "selu_bp", "elu_bp", "lrelu_bp", "thresholdedrelu_bp", "silu_bp", "fused_gelu_bp",
            "squared_relu_bp"};

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void activationGradientsOfInputsOfDifferentTypes(Nd4jBackend backend) {
        // Compare native widening against native DOUBLE without hitting C2b oneDNN
        // BOUNDARY_PICK vendorEdges on FLOAT/HALF/BF16 at x = -1, 0, 6.
        boolean prevHelpers = Nd4j.getEnvironment().helpersAllowed();
        Nd4j.getEnvironment().allowHelpers(false);
        try {
            List<DataType> all = new ArrayList<>(Arrays.asList(NON_FLOATING));
            all.addAll(Arrays.asList(FLOATING));
            List<String> failures = new ArrayList<>();

            // relu passes dL/dz through where x > 0. 1 + 2^-52 is a DOUBLE dL/dz FLOAT cannot hold: beside an INT x the
            // gradient keeps it
            double fine = 1.0 + Math.ulp(1.0);
            INDArray passed = exec(DynamicCustomOp.builder("relu_bp").addInputs(Nd4j.createFromArray(new int[]{2, -2}),
                    Nd4j.createFromArray(new double[]{fine, fine})).build())[0];
            assertEquals(DataType.DOUBLE, passed.dataType(), "relu_bp of INT x with a DOUBLE gradient");
            assertArrayEquals(new double[]{fine, 0}, held(passed), 0.0, "relu_bp of INT x with a DOUBLE gradient");

            // whole x values every type holds exactly; gradient values FLOAT cannot hold, so that computing a DOUBLE
            // gradient in FLOAT is outside the DOUBLE tolerance
            INDArray signed = Nd4j.createFromArray(new double[]{-3, -1, 0, 1, 2, 4});
            INDArray unsigned = Nd4j.createFromArray(new double[]{0, 1, 2, 3, 4, 6});
            INDArray gradient = Nd4j.createFromArray(new double[]{0.1, -1.3, 2.7, 0.3, -0.7, 1.1});
            DataType[] gradientTypes = {DataType.FLOAT, DataType.DOUBLE, DataType.HALF, DataType.INT32};
            for (String name : ACTIVATION_GRADIENTS) {
                Function<INDArray[], DynamicCustomOp> op = in -> DynamicCustomOp.builder(name).addInputs(in).build();
                for (DataType type : all) {
                    INDArray x = (type.isFPType() || type.isSigned() ? signed : unsigned).castTo(type);
                    for (DataType gradientType : gradientTypes)
                        checkAgainstDouble(failures, name + " of " + type + " x with a " + gradientType + " gradient", op,
                                new INDArray[]{x, gradient.castTo(gradientType)},
                                keyedOrJoinOfFloating(type, gradientType));
                }
            }
            assertTrue(failures.isEmpty(), failures.size() + " failures:\n" + String.join("\n", failures));
        } finally {
            Nd4j.getEnvironment().allowHelpers(prevHelpers);
        }
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void sameDiffInfersTheGradientTypeBesideANonFloatingInput(Nd4jBackend backend) {
        DataType floating = Nd4j.defaultFloatingPointType();
        List<DynamicCustomOp> gradientOps = Arrays.asList(new RectifiedLinearDerivative(), new Relu6Derivative(),
                new SigmoidDerivative(), new TanhDerivative(), new SoftPlusBp(), new SoftSignBp(), new HardTanhBp(),
                new HardSigmoidBp(), new CubeBp(), new RationalTanhBp(), new RectifiedTanhBp(), new SeluBp(),
                new EluBp(), new LeakyReLUBp(), new ThresholdReluBp(), new SiLUBp(), new FusedGELUBp(),
                new SquaredReLUBp());
        for (DynamicCustomOp op : gradientOps) {
            String name = op.opName();
            assertEquals(Collections.singletonList(DataType.DOUBLE),
                    op.calculateOutputDataTypes(Arrays.asList(DataType.INT32, DataType.DOUBLE)), name);
            assertEquals(Collections.singletonList(DataType.HALF),
                    op.calculateOutputDataTypes(Arrays.asList(DataType.BOOL, DataType.HALF)), name);
            assertEquals(Collections.singletonList(DataType.HALF),
                    op.calculateOutputDataTypes(Arrays.asList(DataType.HALF, DataType.DOUBLE)), name);
            assertEquals(Collections.singletonList(floating),
                    op.calculateOutputDataTypes(Arrays.asList(DataType.INT64, DataType.INT32)), name);
        }
        // the softmax output argument is never read and takes no part in the type
        LogSoftMaxDerivative logSoftmaxBp = new LogSoftMaxDerivative();
        assertEquals(Collections.singletonList(DataType.DOUBLE), logSoftmaxBp.calculateOutputDataTypes(
                Arrays.asList(DataType.INT64, DataType.DOUBLE, DataType.FLOAT)), "log_softmax_bp");
        assertEquals(Collections.singletonList(floating), logSoftmaxBp.calculateOutputDataTypes(
                Arrays.asList(DataType.INT64, DataType.INT32, DataType.DOUBLE)), "log_softmax_bp");
        assertEquals(Collections.singletonList(DataType.HALF), logSoftmaxBp.calculateOutputDataTypes(
                Arrays.asList(DataType.HALF, DataType.DOUBLE, DataType.DOUBLE)), "log_softmax_bp");

        INDArray x = Nd4j.createFromArray(new int[]{-3, -1, 0, 1, 2, 4});
        INDArray gradient = Nd4j.createFromArray(new double[]{0.1, -1.3, 2.7, 0.3, -0.7, 1.1});
        SameDiff sd = SameDiff.create();
        SDVariable xInGraph = sd.constant("x", x);
        SDVariable gradientInGraph = sd.constant("gradient", gradient);
        Map<String, SDVariable> inGraph = new LinkedHashMap<>();
        inGraph.put("relu_bp", new RectifiedLinearDerivative(sd, xInGraph, gradientInGraph).outputVariable());
        inGraph.put("relu6_bp", new Relu6Derivative(sd, xInGraph, gradientInGraph).outputVariable());
        inGraph.put("sigmoid_bp", new SigmoidDerivative(sd, xInGraph, gradientInGraph).outputVariable());
        inGraph.put("tanh_bp", new TanhDerivative(sd, xInGraph, gradientInGraph).outputVariable());
        inGraph.put("silu_bp", new SiLUBp(sd, xInGraph, gradientInGraph).outputVariable());
        inGraph.put("fused_gelu_bp", new FusedGELUBp(sd, xInGraph, gradientInGraph).outputVariable());
        inGraph.put("squared_relu_bp", new SquaredReLUBp(sd, xInGraph, gradientInGraph).outputVariable());
        for (Map.Entry<String, SDVariable> entry : inGraph.entrySet()) {
            String name = entry.getKey();
            double[] wanted = held(exec(DynamicCustomOp.builder(name)
                    .addInputs(x.castTo(DataType.DOUBLE), gradient).build())[0]);
            assertEquals(DataType.DOUBLE, entry.getValue().dataType(), name);
            assertArrayEquals(wanted, held(entry.getValue().eval()), 1e-12, name);
        }
    }
}
