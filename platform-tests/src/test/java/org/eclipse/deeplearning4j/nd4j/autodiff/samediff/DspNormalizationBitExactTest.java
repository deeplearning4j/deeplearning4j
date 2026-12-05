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
package org.eclipse.deeplearning4j.nd4j.autodiff.samediff;

import lombok.extern.slf4j.Slf4j;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.CsvSource;
import org.junit.jupiter.params.provider.ValueSource;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.execution.DspDebugger;
import org.nd4j.autodiff.samediff.execution.DspPlanAssertions;
import org.nd4j.autodiff.samediff.execution.GraphExecutionMode;
import org.nd4j.autodiff.samediff.internal.InferenceSession;
import org.nd4j.common.config.ND4JSystemProperties;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.impl.layers.convolution.BatchNorm;
import org.nd4j.linalg.api.ops.impl.layers.convolution.BatchNormDerivative;
import org.nd4j.linalg.api.ops.impl.transforms.custom.LayerNormBp;
import org.nd4j.linalg.api.ops.impl.transforms.custom.RmsNormBp;
import org.nd4j.linalg.api.ops.impl.transforms.custom.SkipRmsNorm;
import org.nd4j.linalg.api.ops.impl.transforms.gradient.LogSoftMaxDerivative;
import org.nd4j.linalg.factory.Environment;
import org.nd4j.linalg.factory.Nd4j;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.function.Supplier;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * Row normalizations are reference-checked twice:
 *
 * <ol>
 *   <li><b>Native numerics.</b> The native CUDA ops must agree with a float64 reference:
 *       {@code layer_norm} on rows whose mean dominates their spread (the one-pass
 *       {@code E[x²] − E[x]²} variance cancels catastrophically there), softmax and
 *       log_softmax on rows spanning more than {@code sd_exp}'s ±88 clamp, and
 *       {@code skip_rms_norm} with a bias that joins the residual before normalization.</li>
 *   <li><b>Triton raw bits.</b> A Triton-compiled NORMALIZATION island must reproduce the
 *       native CUDA kernel bit for bit (ADR-0136 §A.11: native ops are the reference;
 *       an emitter is bit-exact or the op stays native). Widths cover power-of-two and
 *       padded rows, single-thread and multi-element-per-thread geometries, a single
 *       {@code [1, N]} row and a rank-1 vector. A slot the emitters cannot reproduce
 *       (softmax over a non-trailing dimension) must stay native and still be correct.</li>
 * </ol>
 *
 * <p><b>Run:</b>
 * <pre>
 *   cd platform-tests &amp;&amp; mvn test \
 *       -Dtest=DspNormalizationBitExactTest \
 *       -Dbackend.artifactId=nd4j-cuda-12.9 \
 *       2&gt;&amp;1 | tee /tmp/dsp-normalization-bit-exact.log
 * </pre>
 */
@Slf4j
@Tag("dsp")
@DisplayName("Row normalization native numerics and Triton raw-bit parity")
public class DspNormalizationBitExactTest {

    private static final int ROWS = 17;
    private static final int TRITON_STEPS = 18;
    private static final double LAYER_NORM_EPSILON = 1e-5;
    private static final double RMS_EPSILON = 1e-6;
    private static final String TRITON_INCLUDE_TYPES = "NORMALIZATION,REDUCTION,ELEMENTWISE";

    @BeforeEach
    public void setUp() {
        System.setProperty(ND4JSystemProperties.DYNAMIC_SHAPE_PLAN_ENABLED, "true");
        InferenceSession.setDynamicShapePlanEnabled(true);
    }

    // ─── Native layer_norm numerics ──────────────────────────────────────────

    @ParameterizedTest(name = "nativeLayerNorm_width{0}")
    @ValueSource(ints = {32, 100, 256, 300, 1024, 2048})
    @DisplayName("Native layer_norm matches a float64 reference on large-mean rows")
    public void testNativeLayerNormMatchesFloat64Reference(int width) {
        float[] input = rowData(ROWS, width, 0x2545f491);
        float[] gain = parameterData(width, 0.5f, 0.75f);
        float[] bias = parameterData(width, -0.25f, 0.5f);

        INDArray inputData = Nd4j.createFromArray(input).reshape(ROWS, width);
        INDArray gainData = Nd4j.createFromArray(gain);
        INDArray biasData = Nd4j.createFromArray(bias);
        try (SameDiff graph = layerNormGraph(ROWS, width)) {
            graph.setGraphExecutionMode(GraphExecutionMode.SLOT_BY_SLOT);
            float[] actual = graph.output(layerNormPlaceholders(inputData, gainData, biasData), "layer_norm")
                    .get("layer_norm").dup().data().asFloat();

            double worst = 0.0;
            int worstIndex = -1;
            for (int row = 0; row < ROWS; row++) {
                double sum = 0.0;
                for (int col = 0; col < width; col++) sum += input[row * width + col];
                double mean = sum / width;
                double varSum = 0.0;
                for (int col = 0; col < width; col++) {
                    double d = input[row * width + col] - mean;
                    varSum += d * d;
                }
                double invStd = 1.0 / Math.sqrt(varSum / width + LAYER_NORM_EPSILON);
                for (int col = 0; col < width; col++) {
                    int i = row * width + col;
                    double expected = (input[i] - mean) * invStd * gain[col] + bias[col];
                    assertTrue(Float.isFinite(actual[i]),
                            String.format("layer_norm width %d row %d col %d is %s", width, row, col, actual[i]));
                    double err = Math.abs(actual[i] - expected);
                    if (err > worst) {
                        worst = err;
                        worstIndex = i;
                    }
                }
            }
            log.info("native layer_norm width {}: worst |err| vs float64 = {} at {}", width, worst, worstIndex);
            // Normalized outputs are O(1); float32 two-pass error on these rows is ~1e-4.
            assertTrue(worst <= 2e-3, String.format(
                    "native layer_norm width %d: worst |err| %.3e at row %d col %d exceeds 2e-3",
                    width, worst, worstIndex / width, worstIndex % width));
        } finally {
            inputData.close();
            gainData.close();
            biasData.close();
        }
    }

    // ─── Triton raw-bit parity ───────────────────────────────────────────────

    @ParameterizedTest(name = "tritonLayerNorm_width{0}")
    @ValueSource(ints = {32, 100, 256, 300, 1024, 2048})
    @DisplayName("Triton layer_norm matches native CUDA raw bits")
    public void testTritonLayerNormMatchesNativeRawBits(int width) {
        INDArray inputData = Nd4j.createFromArray(rowData(ROWS, width, 0x6a09e667)).reshape(ROWS, width);
        INDArray gainData = Nd4j.createFromArray(parameterData(width, 0.5f, 0.75f));
        INDArray biasData = Nd4j.createFromArray(parameterData(width, -0.25f, 0.5f));
        try {
            assertTritonMatchesNative("layer_norm", width, () -> layerNormGraph(ROWS, width),
                    layerNormPlaceholders(inputData, gainData, biasData), true, "layer_norm");
        } finally {
            inputData.close();
            gainData.close();
            biasData.close();
        }
    }

    @ParameterizedTest(name = "tritonRmsNorm_width{0}")
    @ValueSource(ints = {100, 300, 896, 1000})
    @DisplayName("Triton rms_norm on padded rows matches native CUDA raw bits")
    public void testTritonRmsNormPaddedRowsMatchNativeRawBits(int width) {
        INDArray inputData = Nd4j.createFromArray(rowData(ROWS, width, 0x3c6ef372)).reshape(ROWS, width);
        INDArray gammaData = Nd4j.createFromArray(parameterData(width, 0.5f, 0.75f));
        try {
            assertTritonMatchesNative("rms_norm", width, () -> rmsNormGraph(ROWS, width),
                    rmsNormPlaceholders(inputData, gammaData), true, "rms_norm");
        } finally {
            inputData.close();
            gammaData.close();
        }
    }

    @ParameterizedTest(name = "tritonSoftmax_width{0}")
    @ValueSource(ints = {32, 100, 256, 1000})
    @DisplayName("Triton softmax matches native CUDA raw bits")
    public void testTritonSoftmaxMatchesNativeRawBits(int width) {
        INDArray inputData = Nd4j.createFromArray(rowData(ROWS, width, 0x510e527f)).reshape(ROWS, width);
        try {
            assertTritonMatchesNative("softmax", width, () -> softmaxGraph(false, 1, ROWS, width),
                    inputPlaceholder(inputData), true, "softmax");
        } finally {
            inputData.close();
        }
    }

    @ParameterizedTest(name = "tritonLogSoftmax_width{0}")
    @ValueSource(ints = {32, 100, 256, 1000})
    @DisplayName("Triton log_softmax matches native CUDA raw bits")
    public void testTritonLogSoftmaxMatchesNativeRawBits(int width) {
        INDArray inputData = Nd4j.createFromArray(rowData(ROWS, width, 0x510e527f)).reshape(ROWS, width);
        try {
            assertTritonMatchesNative("log_softmax", width, () -> softmaxGraph(true, 1, ROWS, width),
                    inputPlaceholder(inputData), true, "log_softmax");
        } finally {
            inputData.close();
        }
    }

    /**
     * One row, as a {@code [1, N]} matrix ({@code rank2=true}) and as a rank-1 vector.
     * Native softmax sends a vector through the same TAD kernel as a matrix row, and the
     * Triton module sees a single program; both must still match raw bits.
     */
    @ParameterizedTest(name = "tritonSingleRow_{0}_width{1}_rank2{2}")
    @CsvSource({
            "softmax,100,true", "softmax,1000,false",
            "log_softmax,300,true", "log_softmax,100,false",
            "rms_norm,896,true", "rms_norm,100,false",
            "layer_norm,1024,true", "layer_norm,300,false"
    })
    @DisplayName("Triton row normalizations on a single row or vector match native CUDA raw bits")
    public void testTritonSingleRowMatchesNativeRawBits(String op, int width, boolean rank2) {
        long[] shape = rank2 ? new long[] {1, width} : new long[] {width};
        INDArray inputData = Nd4j.createFromArray(rowData(1, width, 0x9b05688c)).reshape(shape);
        INDArray gainData = Nd4j.createFromArray(parameterData(width, 0.5f, 0.75f));
        INDArray biasData = Nd4j.createFromArray(parameterData(width, -0.25f, 0.5f));
        try {
            Supplier<SameDiff> factory;
            Map<String, INDArray> placeholders;
            switch (op) {
                case "softmax":
                case "log_softmax":
                    factory = () -> softmaxGraph(op.equals("log_softmax"), shape.length - 1, shape);
                    placeholders = inputPlaceholder(inputData);
                    break;
                case "rms_norm":
                    factory = () -> rmsNormGraph(shape);
                    placeholders = rmsNormPlaceholders(inputData, gainData);
                    break;
                case "layer_norm":
                    factory = () -> layerNormGraph(shape);
                    placeholders = layerNormPlaceholders(inputData, gainData, biasData);
                    break;
                default:
                    throw new IllegalArgumentException("Unknown op " + op);
            }
            assertTritonMatchesNative(op + (rank2 ? " [1,N]" : " [N]"), width, factory, placeholders, true, op);
        } finally {
            inputData.close();
            gainData.close();
            biasData.close();
        }
    }

    /**
     * Rows spanning several hundred units put most logits more than 88 below the row
     * max, where {@code sd_exp} clamps. log_softmax must stay {@code (x − max) − log(sum)}
     * (a {@code log(exp(x − max) / sum)} form floors at −88), and softmax must still
     * normalize. Native is checked against float64, then Triton against native raw bits.
     */
    @ParameterizedTest(name = "wideSpread_{0}_width{1}")
    @CsvSource({"softmax,100", "softmax,1000", "log_softmax,100", "log_softmax,1000"})
    @DisplayName("softmax/log_softmax beyond the exp clamp match float64 natively and native raw bits in Triton")
    public void testWideSpreadSoftmaxMatchesFloat64AndNativeRawBits(String op, int width) {
        boolean logSoftmax = op.equals("log_softmax");
        float[] input = wideSpreadRowData(ROWS, width, 0x1f83d9ab);
        INDArray inputData = Nd4j.createFromArray(input).reshape(ROWS, width);
        try {
            Map<String, float[]> nativeOutputs = assertTritonMatchesNative(op + " wide spread", width,
                    () -> softmaxGraph(logSoftmax, 1, ROWS, width), inputPlaceholder(inputData), true, op);
            float[] actual = nativeOutputs.get(op);
            double worst = 0.0;
            int worstIndex = -1;
            for (int row = 0; row < ROWS; row++) {
                double max = Double.NEGATIVE_INFINITY;
                for (int col = 0; col < width; col++) max = Math.max(max, input[row * width + col]);
                double sum = 0.0;
                for (int col = 0; col < width; col++) sum += Math.exp(input[row * width + col] - max);
                double logSum = Math.log(sum);
                for (int col = 0; col < width; col++) {
                    int i = row * width + col;
                    double shifted = input[i] - max;
                    double expected = logSoftmax ? shifted - logSum : Math.exp(shifted) / sum;
                    // log_softmax reaches ~-400 here: allow float rounding relative to the
                    // magnitude. softmax outputs are in [0, 1].
                    double tolerance = logSoftmax ? 1e-6 * Math.max(1.0, Math.abs(expected)) : 2e-6;
                    double err = Math.abs(actual[i] - expected);
                    if (err / tolerance > worst) {
                        worst = err / tolerance;
                        worstIndex = i;
                    }
                }
            }
            log.info("native {} wide spread width {}: worst |err|/tolerance = {} at {}", op, width, worst, worstIndex);
            assertTrue(worst <= 1.0, String.format("native %s width %d: row %d col %d is %s, %.2fx the tolerance",
                    op, width, worstIndex / width, worstIndex % width, actual[worstIndex], worst));
        } finally {
            inputData.close();
        }
    }

    /**
     * skip_rms_norm adds skip and the optional bias into the residual in its accumulator
     * type before normalizing ({@code hidden = x + skip [+ bias]}), and returns that
     * hidden row as its second output. Both outputs are checked against float64 and
     * Triton against native raw bits.
     */
    @ParameterizedTest(name = "tritonSkipRmsNorm_width{0}_bias{1}")
    @CsvSource({"100,true", "100,false", "896,true", "1000,true", "1000,false"})
    @DisplayName("Triton skip_rms_norm (with and without bias) matches native CUDA raw bits on both outputs")
    public void testTritonSkipRmsNormMatchesNativeRawBits(int width, boolean withBias) {
        float[] input = rowData(ROWS, width, 0x5be0cd19);
        float[] skip = rowData(ROWS, width, 0x7137449);
        float[] gamma = parameterData(width, 0.5f, 0.75f);
        float[] bias = parameterData(width, -0.25f, 0.5f);
        INDArray inputData = Nd4j.createFromArray(input).reshape(ROWS, width);
        INDArray skipData = Nd4j.createFromArray(skip).reshape(ROWS, width);
        INDArray gammaData = Nd4j.createFromArray(gamma);
        INDArray biasData = Nd4j.createFromArray(bias);
        Map<String, INDArray> placeholders = new LinkedHashMap<>();
        placeholders.put("input", inputData);
        placeholders.put("skip", skipData);
        placeholders.put("gamma", gammaData);
        if (withBias) placeholders.put("bias", biasData);
        try {
            Map<String, float[]> nativeOutputs = assertTritonMatchesNative(
                    "skip_rms_norm" + (withBias ? " +bias" : ""), width, () -> {
                        SameDiff graph = SameDiff.create();
                        SDVariable x = graph.placeHolder("input", DataType.FLOAT, ROWS, width);
                        SDVariable s = graph.placeHolder("skip", DataType.FLOAT, ROWS, width);
                        SDVariable g = graph.placeHolder("gamma", DataType.FLOAT, width);
                        SDVariable b = withBias ? graph.placeHolder("bias", DataType.FLOAT, width) : null;
                        SDVariable[] outputs = new SkipRmsNorm(graph, x, s, g, b, RMS_EPSILON, 2).outputVariables();
                        outputs[0].rename("skip_rms_norm");
                        outputs[1].rename("hidden");
                        return graph;
                    }, placeholders, true, "skip_rms_norm", "hidden");

            float[] normalized = nativeOutputs.get("skip_rms_norm");
            float[] hidden = nativeOutputs.get("hidden");
            double worst = 0.0;
            String worstAt = "";
            for (int row = 0; row < ROWS; row++) {
                double[] v = new double[width];
                double sumSq = 0.0;
                for (int col = 0; col < width; col++) {
                    int i = row * width + col;
                    v[col] = (double) input[i] + skip[i] + (withBias ? bias[col] : 0.0);
                    sumSq += v[col] * v[col];
                }
                double inv = 1.0 / Math.sqrt(sumSq / width + RMS_EPSILON);
                for (int col = 0; col < width; col++) {
                    int i = row * width + col;
                    double expectedOut = v[col] * inv * gamma[col];
                    double outRatio = Math.abs(normalized[i] - expectedOut) / (1e-5 * Math.max(1.0, Math.abs(expectedOut)));
                    double hiddenRatio = Math.abs(hidden[i] - v[col]) / (1e-6 * Math.max(1.0, Math.abs(v[col])));
                    if (outRatio > worst) {
                        worst = outRatio;
                        worstAt = String.format("output row %d col %d: %s vs %s", row, col, normalized[i], expectedOut);
                    }
                    if (hiddenRatio > worst) {
                        worst = hiddenRatio;
                        worstAt = String.format("hidden row %d col %d: %s vs %s", row, col, hidden[i], v[col]);
                    }
                }
            }
            log.info("native skip_rms_norm width {} bias {}: worst |err|/tolerance = {} ({})", width, withBias, worst, worstAt);
            assertTrue(worst <= 1.0, String.format("native skip_rms_norm width %d bias %s: %s is %.2fx the tolerance",
                    width, withBias, worstAt, worst));
        } finally {
            inputData.close();
            skipData.close();
            gammaData.close();
            biasData.close();
        }
    }

    /**
     * Softmax over dimension 0 of a {@code [ROWS, N]} input normalizes columns. Whether
     * the current Triton emitter admits this non-trailing-axis reduction or declines it
     * is read from the plan's own island count (logged, not hard-asserted — see
     * {@link #assertTritonMatchesNative}), since that is a lowering-coverage fact that
     * can change. What must always hold, and what this test asserts, is that the TRITON
     * plan produces the native, float64-correct columns regardless of which lane ran it.
     */
    @ParameterizedTest(name = "softmaxDim0_width{0}")
    @ValueSource(ints = {32, 300})
    @DisplayName("Softmax over a non-trailing dimension stays native and correct under TRITON")
    public void testSoftmaxNonTrailingDimensionStaysNativeAndCorrect(int width) {
        float[] input = rowData(ROWS, width, 0x428a2f98);
        INDArray inputData = Nd4j.createFromArray(input).reshape(ROWS, width);
        try {
            float[] actual = assertTritonMatchesNative("softmax dim 0", width,
                    () -> softmaxGraph(false, 0, ROWS, width), inputPlaceholder(inputData), false, "softmax")
                    .get("softmax");
            double worst = 0.0;
            int worstIndex = -1;
            for (int col = 0; col < width; col++) {
                double max = Double.NEGATIVE_INFINITY;
                for (int row = 0; row < ROWS; row++) max = Math.max(max, input[row * width + col]);
                double sum = 0.0;
                for (int row = 0; row < ROWS; row++) sum += Math.exp(input[row * width + col] - max);
                for (int row = 0; row < ROWS; row++) {
                    int i = row * width + col;
                    double err = Math.abs(actual[i] - Math.exp(input[i] - max) / sum);
                    if (err > worst) {
                        worst = err;
                        worstIndex = i;
                    }
                }
            }
            log.info("softmax dim 0 width {}: worst |err| vs float64 = {} at {}", width, worst, worstIndex);
            assertTrue(worst <= 2e-6, String.format("softmax dim 0 width %d: worst |err| %.3e at row %d col %d",
                    width, worst, worstIndex / width, worstIndex % width));
        } finally {
            inputData.close();
        }
    }

    /**
     * A float input with a double gamma makes rmsNormKernel accumulate in double, adding
     * epsilon as the double the op carries. The emitter widens to f64 and binds epsilon
     * as an f64 constant, so it replays the slot whether or not epsilon is exactly a
     * float ({@code 2^-20}, {@code 1e-6}). Both must be bit-identical to native and
     * close to float64.
     */
    @ParameterizedTest(name = "rmsNormDoubleGamma_width{0}_floatExactEps{1}")
    @CsvSource({"100,true", "896,true", "100,false", "896,false"})
    @DisplayName("rms_norm with a double gamma replays the double accumulator")
    public void testRmsNormDoubleGammaMatchesNative(int width, boolean floatExactEpsilon) {
        double epsilon = floatExactEpsilon ? Math.scalb(1.0, -20) : 1e-6;
        float[] input = rowData(ROWS, width, 0x243f6a88);
        float[] gammaFloat = parameterData(width, 0.5f, 0.75f);
        double[] gamma = new double[width];
        for (int i = 0; i < width; i++) gamma[i] = gammaFloat[i] + 1e-9 * (i % 7);
        INDArray inputData = Nd4j.createFromArray(input).reshape(ROWS, width);
        INDArray gammaData = Nd4j.createFromArray(gamma);
        try {
            float[] actual = assertTritonMatchesNative("rms_norm f64 gamma eps " + epsilon, width, () -> {
                SameDiff graph = SameDiff.create();
                SDVariable x = graph.placeHolder("input", DataType.FLOAT, ROWS, width);
                SDVariable g = graph.placeHolder("gamma", DataType.DOUBLE, width);
                graph.nn.rmsNorm("rms_norm", x, g, epsilon);
                return graph;
            }, rmsNormPlaceholders(inputData, gammaData), true, "rms_norm").get("rms_norm");

            double worst = 0.0;
            String worstAt = "";
            for (int row = 0; row < ROWS; row++) {
                double sumSq = 0.0;
                for (int col = 0; col < width; col++) sumSq += (double) input[row * width + col] * input[row * width + col];
                double inv = 1.0 / Math.sqrt(sumSq / width + epsilon);
                for (int col = 0; col < width; col++) {
                    int i = row * width + col;
                    // The accumulator is double, so only the final float store rounds.
                    double expected = (float) (input[i] * inv * gamma[col]);
                    double ratio = Math.abs(actual[i] - expected) / Math.max(Math.ulp((float) expected), Float.MIN_NORMAL);
                    if (ratio > worst) {
                        worst = ratio;
                        worstAt = String.format("row %d col %d: %s vs %s", row, col, actual[i], expected);
                    }
                }
            }
            log.info("native rms_norm f64 gamma width {} eps {}: worst {} ulp ({})", width, epsilon, worst, worstAt);
            assertTrue(worst <= 1.0, String.format("native rms_norm f64 gamma width %d: %s is %.2f ulp off float64",
                    width, worstAt, worst));
        } finally {
            inputData.close();
            gammaData.close();
        }
    }

    /**
     * rms_norm_bp and layer_norm_bp have no bit-exact Triton lowering, so they must run
     * natively inside a TRITON plan whose forward normalization does compile. Their
     * gradients — including the cross-row dgamma/dbeta reductions — must equal native on
     * every replay; a lane that accumulated into those buffers would drift step by step.
     */
    @ParameterizedTest(name = "backward_{0}_width{1}")
    @CsvSource({"rms_norm_bp,100", "rms_norm_bp,896", "layer_norm_bp,100", "layer_norm_bp,1000"})
    @DisplayName("Backward normalizations stay native in a TRITON plan and match native raw bits on every replay")
    public void testBackwardNormalizationMatchesNativeRawBits(String op, int width) {
        boolean rms = op.equals("rms_norm_bp");
        INDArray inputData = Nd4j.createFromArray(rowData(ROWS, width, 0x13198a2e)).reshape(ROWS, width);
        INDArray gradData = Nd4j.createFromArray(rowData(ROWS, width, 0x03707344)).reshape(ROWS, width);
        INDArray gainData = Nd4j.createFromArray(parameterData(width, 0.5f, 0.75f));
        INDArray biasData = Nd4j.createFromArray(parameterData(width, -0.25f, 0.5f));
        Map<String, INDArray> placeholders = new LinkedHashMap<>();
        placeholders.put("input", inputData);
        placeholders.put("grad", gradData);
        placeholders.put("gain", gainData);
        if (!rms) placeholders.put("bias", biasData);
        try {
            Supplier<SameDiff> factory = () -> {
                SameDiff graph = SameDiff.create();
                SDVariable x = graph.placeHolder("input", DataType.FLOAT, ROWS, width);
                SDVariable dy = graph.placeHolder("grad", DataType.FLOAT, ROWS, width);
                SDVariable g = graph.placeHolder("gain", DataType.FLOAT, width);
                if (rms) {
                    graph.nn.rmsNorm("forward", x, g, RMS_EPSILON);
                    SDVariable[] grads = new RmsNormBp(graph, x, dy, g, RMS_EPSILON).outputVariables();
                    grads[0].rename("dLdx");
                    grads[1].rename("dLdg");
                } else {
                    SDVariable b = graph.placeHolder("bias", DataType.FLOAT, width);
                    graph.nn.layerNorm("forward", x, g, b, false, 1);
                    SDVariable[] grads = new LayerNormBp(graph, x, g, b, dy, false, 1).outputVariables();
                    grads[0].rename("dLdx");
                    grads[1].rename("dLdg");
                    grads[2].rename("dLdb");
                }
                return graph;
            };
            String[] outputs = rms ? new String[] {"forward", "dLdx", "dLdg"}
                                   : new String[] {"forward", "dLdx", "dLdg", "dLdb"};
            assertTritonMatchesNative(op, width, factory, placeholders, true, outputs);
        } finally {
            inputData.close();
            gradData.close();
            gainData.close();
            biasData.close();
        }
    }

    /**
     * log_softmax_bp gained a new central KernelSpec row (NORMALIZATION, {@code
     * logSoftmaxBpProgram}: the row recomputes {@code s = softmax(x)} itself via the same two
     * passes forward softmax/log_softmax run, then a third independent SUM pass folds raw
     * gradO) but no graph-backend lane lowers it yet, the same unwired state {@code
     * matmul_bp}'s own backward-pair program is in. This proves the new row does not break DSP
     * plan compilation: the op must still execute, and match native eager bit-for-bit, inside a
     * TRITON-configured plan where it is expected to decline to native ({@code expectIsland =
     * false}). The op's own third operand ("softmaxOut") is wired to the forward output purely
     * to satisfy shape/dtype admission — native never reads it (see logSoftmaxBpProgram's own
     * comment, NormContract.cpp).
     */
    @ParameterizedTest(name = "logSoftmaxBp_dim{0}_width{1}")
    @CsvSource({"-1,100", "-1,896", "0,32"})
    @DisplayName("log_softmax_bp stays native-correct inside a TRITON plan (central row only, no lane lowering yet)")
    public void testLogSoftmaxBackwardMatchesNativeRawBits(int dimension, int width) {
        INDArray inputData = Nd4j.createFromArray(rowData(ROWS, width, 0x243f6a88)).reshape(ROWS, width);
        INDArray gradData = Nd4j.createFromArray(rowData(ROWS, width, 0x85a308d3)).reshape(ROWS, width);
        Map<String, INDArray> placeholders = new LinkedHashMap<>();
        placeholders.put("input", inputData);
        placeholders.put("grad", gradData);
        try {
            Supplier<SameDiff> factory = () -> {
                SameDiff graph = SameDiff.create();
                SDVariable x = graph.placeHolder("input", DataType.FLOAT, ROWS, width);
                SDVariable dy = graph.placeHolder("grad", DataType.FLOAT, ROWS, width);
                SDVariable forward = graph.nn.logSoftmax("log_softmax", x, dimension);
                SDVariable grad = new LogSoftMaxDerivative(graph, x, dy, forward, dimension).outputVariables()[0];
                grad.rename("dLdx");
                return graph;
            };
            assertTritonMatchesNative("log_softmax_bp", width, factory, placeholders, false, "log_softmax", "dLdx");
        } finally {
            inputData.close();
            gradData.close();
        }
    }

    /**
     * batchnorm_bp gained a new central KernelSpec row (NORMALIZATION, SUPPLIED_MOMENTS,
     * {@code batchnormBpProgram}: three REDUCE passes plus the parameter-gradient outputs) but
     * no graph-backend lane lowers it yet, the same unwired state log_softmax_bp's own row is
     * in. This proves the new row does not break DSP plan compilation across every applyScale/
     * applyOffset combination, including dLdMean/dLdVariance's own constant-0 outputs (native
     * zeroes them at the end — they are scratch storage during the computation, never real
     * gradients — see batchnormBpProgram's own comment, NormContract.cpp).
     */
    @ParameterizedTest(name = "batchNormBp_width{0}_scale{1}_offset{2}")
    @CsvSource({"64,true,true", "64,true,false", "64,false,true", "64,false,false", "896,true,true"})
    @DisplayName("batchnorm_bp stays native-correct inside a TRITON plan (central row only, no lane lowering yet)")
    public void testBatchNormBackwardMatchesNativeRawBits(int width, boolean applyScale, boolean applyOffset) {
        final int axis = 1;
        final double eps = 1e-5;
        INDArray inputData = Nd4j.createFromArray(rowData(ROWS, width, 0x9e3779b9)).reshape(ROWS, width);
        INDArray gradData = Nd4j.createFromArray(rowData(ROWS, width, 0x7f4a7c15)).reshape(ROWS, width);
        INDArray meanData = Nd4j.createFromArray(parameterData(width, 0.1f, 0.4f));
        INDArray varianceData = Nd4j.createFromArray(parameterData(width, 0.5f, 1.5f));
        INDArray gammaData = Nd4j.createFromArray(parameterData(width, 0.5f, 0.75f));
        INDArray betaData = Nd4j.createFromArray(parameterData(width, -0.25f, 0.5f));
        Map<String, INDArray> placeholders = new LinkedHashMap<>();
        placeholders.put("input", inputData);
        placeholders.put("grad", gradData);
        placeholders.put("mean", meanData);
        placeholders.put("variance", varianceData);
        if (applyScale) placeholders.put("gamma", gammaData);
        if (applyOffset) placeholders.put("beta", betaData);
        List<String> outputNames = new ArrayList<>(Arrays.asList("forward", "dLdx"));
        if (applyScale) outputNames.add("dLdg");
        if (applyOffset) outputNames.add("dLdb");
        try {
            Supplier<SameDiff> factory = () -> {
                SameDiff graph = SameDiff.create();
                SDVariable x = graph.placeHolder("input", DataType.FLOAT, ROWS, width);
                SDVariable dy = graph.placeHolder("grad", DataType.FLOAT, ROWS, width);
                SDVariable mean = graph.placeHolder("mean", DataType.FLOAT, width);
                SDVariable variance = graph.placeHolder("variance", DataType.FLOAT, width);
                SDVariable gamma = applyScale ? graph.placeHolder("gamma", DataType.FLOAT, width) : null;
                SDVariable beta = applyOffset ? graph.placeHolder("beta", DataType.FLOAT, width) : null;
                new BatchNorm(graph, x, mean, variance, gamma, beta, eps, new int[] {axis}).outputVariables()[0]
                        .rename("forward");
                List<SDVariable> ins = new ArrayList<>(Arrays.asList(x, mean, variance));
                if (gamma != null) ins.add(gamma);
                if (beta != null) ins.add(beta);
                ins.add(dy);
                SDVariable[] grads = BatchNormDerivative.derivativeBuilder()
                        .sameDiff(graph)
                        .inputFunctions(ins.toArray(new SDVariable[0]))
                        .applyGamma(applyScale)
                        .applyBeta(applyOffset)
                        .epsilon(eps)
                        .axis(new int[] {axis})
                        .build()
                        .outputVariables();
                grads[0].rename("dLdx");
                int next = 3;
                if (applyScale) grads[next++].rename("dLdg");
                if (applyOffset) grads[next].rename("dLdb");
                return graph;
            };
            assertTritonMatchesNative("batchnorm_bp", width, factory, placeholders, false,
                    outputNames.toArray(new String[0]));
        } finally {
            inputData.close();
            gradData.close();
            meanData.close();
            varianceData.close();
            gammaData.close();
            betaData.close();
        }
    }

    // ─── Fixtures ────────────────────────────────────────────────────────────

    /**
     * Runs the graph slot-by-slot for the native reference, then under TRITON until it
     * replays, comparing raw bits of every named output at every step. With
     * {@code expectIsland=true} the plan must contain a compiled Triton island — a plan
     * whose slots all stayed native would match trivially, so this proves the island
     * path was actually exercised. With {@code expectIsland=false} the caller is
     * asserting a DECLINE, which is current-coverage-dependent (a future emitter could
     * legitimately start admitting the slot) — this method does not hard-fail that
     * direction; it logs the plan's own island count for diagnostics so the test still
     * catches a real decline-path regression without breaking on a coverage
     * improvement. The bit-exact comparison against the native reference, which is the
     * actual correctness contract, runs unconditionally either way. Returns the native
     * outputs.
     */
    private Map<String, float[]> assertTritonMatchesNative(String label, int width, Supplier<SameDiff> factory,
                                                           Map<String, INDArray> placeholders, boolean expectIsland,
                                                           String... outputNames) {
        assumeTrue(Nd4j.backends().isCudaAvailable(),
                "raw-bit parity targets the native CUDA reduction tree — skipping without CUDA");
        assumeTrue(Nd4j.getNativeOps().isTritonAvailable(), "Triton unavailable — skipping");

        Map<String, float[]> reference = new LinkedHashMap<>();
        try (SameDiff nativeGraph = factory.get()) {
            nativeGraph.setGraphExecutionMode(GraphExecutionMode.SLOT_BY_SLOT);
            Map<String, INDArray> outputs = nativeGraph.output(placeholders, outputNames);
            for (String name : outputNames) reference.put(name, outputs.get(name).dup().data().asFloat());
        }

        Environment environment = Nd4j.getEnvironment();
        boolean compileAllBefore = environment.tritonCompileAll();
        boolean alwaysCompileBefore = environment.tritonAlwaysCompile();
        String includeTypesBefore = environment.tritonIncludeTypes();
        try {
            environment.setTritonCompileAll(true);
            environment.setTritonAlwaysCompile(true);
            environment.setTritonIncludeTypes(TRITON_INCLUDE_TYPES);

            try (SameDiff tritonGraph = factory.get()) {
                tritonGraph.setGraphExecutionMode(GraphExecutionMode.TRITON);
                for (int step = 0; step < TRITON_STEPS; step++) {
                    Map<String, INDArray> outputs = tritonGraph.output(placeholders, outputNames);
                    for (String name : outputNames) {
                        assertRawBitsEqual(label + " " + name, width, step, reference.get(name),
                                outputs.get(name).dup().data().asFloat());
                    }
                }
                int islands = 0;
                DspDebugger.PlanReport report = DspDebugger.attach(tritonGraph).analyzePlan();
                for (int seg = 0; seg < report.numSegments; seg++) {
                    islands += DspPlanAssertions.getSegmentIslandUnitCount(tritonGraph, seg);
                }
                if (expectIsland) {
                    assertTrue(islands > 0, label + " width " + width + ": no Triton island compiled across "
                            + report.numSegments + " segment(s), so the raw-bit comparison exercised native only");
                } else {
                    // Current coverage declines this slot (see the caller's rationale for why),
                    // but that is a lowering-coverage fact, not a guarantee -- a future emitter
                    // could legitimately start admitting it. Log, don't hard-assert, so this
                    // test survives a coverage improvement; the bit-exact comparison above
                    // already proves correctness whichever way the plan placed it.
                    log.info("{} width {}: islands={} (compiled={})", label, width, islands, islands > 0);
                }
            }
        } finally {
            environment.setTritonCompileAll(compileAllBefore);
            environment.setTritonAlwaysCompile(alwaysCompileBefore);
            environment.setTritonIncludeTypes(includeTypesBefore);
        }
        return reference;
    }

    private static void assertRawBitsEqual(String op, int width, int step, float[] expected, float[] actual) {
        assertEquals(expected.length, actual.length, op + " output length");
        List<Integer> mismatches = new ArrayList<>();
        int maxUlp = 0;
        for (int i = 0; i < expected.length; i++) {
            int e = Float.floatToRawIntBits(expected[i]);
            int a = Float.floatToRawIntBits(actual[i]);
            if (e != a) {
                mismatches.add(i);
                maxUlp = Math.max(maxUlp, Math.abs(e - a));
            }
        }
        if (mismatches.isEmpty()) return;
        StringBuilder shown = new StringBuilder();
        for (int p = 0; p < Math.min(6, mismatches.size()); p++) {
            int i = mismatches.get(p);
            shown.append(String.format(" [row=%d col=%d native=0x%08x triton=0x%08x]", i / width, i % width,
                    Float.floatToRawIntBits(expected[i]), Float.floatToRawIntBits(actual[i])));
        }
        assertEquals(0, mismatches.size(), String.format("%s width %d step %d: %d/%d elements differ (max %d ulp)%s",
                op, width, step, mismatches.size(), expected.length, maxUlp, shown));
    }

    private static SameDiff softmaxGraph(boolean logSoftmax, int dimension, long... shape) {
        SameDiff graph = SameDiff.create();
        SDVariable input = graph.placeHolder("input", DataType.FLOAT, shape);
        if (logSoftmax) {
            graph.nn.logSoftmax("log_softmax", input, dimension);
        } else {
            graph.nn.softmax("softmax", input, dimension);
        }
        return graph;
    }

    private static SameDiff rmsNormGraph(long... shape) {
        SameDiff graph = SameDiff.create();
        SDVariable input = graph.placeHolder("input", DataType.FLOAT, shape);
        SDVariable gamma = graph.placeHolder("gamma", DataType.FLOAT, shape[shape.length - 1]);
        graph.nn.rmsNorm("rms_norm", input, gamma, RMS_EPSILON);
        return graph;
    }

    private static SameDiff layerNormGraph(long... shape) {
        SameDiff graph = SameDiff.create();
        SDVariable input = graph.placeHolder("input", DataType.FLOAT, shape);
        SDVariable gain = graph.placeHolder("gain", DataType.FLOAT, shape[shape.length - 1]);
        SDVariable bias = graph.placeHolder("bias", DataType.FLOAT, shape[shape.length - 1]);
        graph.nn.layerNorm("layer_norm", input, gain, bias, false, shape.length - 1);
        return graph;
    }

    private static Map<String, INDArray> inputPlaceholder(INDArray input) {
        Map<String, INDArray> placeholders = new LinkedHashMap<>();
        placeholders.put("input", input);
        return placeholders;
    }

    private static Map<String, INDArray> rmsNormPlaceholders(INDArray input, INDArray gamma) {
        Map<String, INDArray> placeholders = new LinkedHashMap<>();
        placeholders.put("input", input);
        placeholders.put("gamma", gamma);
        return placeholders;
    }

    private static Map<String, INDArray> layerNormPlaceholders(INDArray input, INDArray gain, INDArray bias) {
        Map<String, INDArray> placeholders = new LinkedHashMap<>();
        placeholders.put("input", input);
        placeholders.put("gain", gain);
        placeholders.put("bias", bias);
        return placeholders;
    }

    /**
     * Rows cycle through three regimes: centred unit spread, a moderate offset, and an
     * offset of 100 with spread 0.1 — the regime where E[x²] − E[x]² loses every
     * significant bit of the variance in float32.
     */
    private static float[] rowData(int rows, int width, int seed) {
        float[] values = new float[rows * width];
        int state = seed;
        for (int row = 0; row < rows; row++) {
            float offset;
            float spread;
            switch (row % 3) {
                case 0: offset = 0.25f; spread = 1.0f; break;
                case 1: offset = 3.0f; spread = 0.5f; break;
                default: offset = 100.0f; spread = 0.1f; break;
            }
            for (int col = 0; col < width; col++) {
                state = state * 1664525 + 1013904223;
                float unit = ((state >>> 8) & 0xffff) / 65536.0f - 0.5f;
                values[row * width + col] = offset + 2.0f * spread * unit;
            }
        }
        return values;
    }

    /** Logits spanning ±150 or ±250 around a row offset: most lanes sit beyond exp's -88 clamp. */
    private static float[] wideSpreadRowData(int rows, int width, int seed) {
        float[] values = new float[rows * width];
        int state = seed;
        for (int row = 0; row < rows; row++) {
            float offset = (row % 2 == 0) ? 0.0f : -50.0f;
            float spread = (row % 2 == 0) ? 150.0f : 250.0f;
            for (int col = 0; col < width; col++) {
                state = state * 1664525 + 1013904223;
                float unit = ((state >>> 8) & 0xffff) / 65536.0f - 0.5f;
                values[row * width + col] = offset + 2.0f * spread * unit;
            }
        }
        return values;
    }

    private static float[] parameterData(int width, float base, float span) {
        float[] values = new float[width];
        for (int i = 0; i < width; i++) {
            values[i] = base + span * (((i * 37) & 127) / 128.0f);
        }
        return values;
    }
}
