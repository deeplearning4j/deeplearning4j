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
package org.eclipse.deeplearning4j.frameworkimport.frameworkimport.onnx;

import onnx.Onnx;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.common.tests.tags.TagNames;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.executioner.OpExecutioner;
import org.nd4j.linalg.api.ops.impl.layers.recurrent.GRU;
import org.nd4j.linalg.api.ops.impl.layers.recurrent.GRUBp;
import org.nd4j.linalg.indexing.NDArrayIndex;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.onnxruntime.runner.OnnxRuntimeRunner;
import org.nd4j.samediff.frameworkimport.onnx.importer.OnnxFrameworkImporter;

import java.io.File;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

import static org.eclipse.deeplearning4j.frameworkimport.frameworkimport.onnx.OnnxOpTestHelper.*;
import static org.junit.jupiter.api.Assertions.*;

/**
 * ONNX GRU import against the ONNX operator spec.
 * <p>
 * ONNX packs gates [z, r, h] and splits the bias into Wb and Rb; with linear_before_reset = 0 the hidden gate is
 * ht = tanh(Xt Wh^T + (rt (.) Ht-1) Rh^T + Rbh + Wbh), with linear_before_reset = 1 it is
 * ht = tanh(Xt Wh^T + Wbh + rt (.) (Ht-1 Rh^T + Rbh)). The native gru op packs [r, u, c] and models the two forms
 * with its linearBeforeReset mode and recurrent cell bias, so each case here uses non-zero, distinct Wb and Rb for
 * every gate: a wrong gate order, a dropped Rb half or Rbh on the wrong side of the reset product all change Y.
 * <p>
 * Every expectation comes from {@link #referenceGru}, a plain loop over the ONNX equations in double precision.
 * ONNX Runtime runs the same model as an independent check of that reference. Its CPU GRU kernel rejects layout = 1
 * (deep_cpu_gru.h: "Batchwise recurrent operations (layout == 1) are not supported"), so a batch-major case is
 * cross-checked by running ONNX Runtime on the same GRU in layout 0 -- the identical recurrence over the transposed
 * X / initial_h -- and transposing its Y / Y_h back to batch-major. All tensors are graph inputs, so the import cannot
 * fold them.
 */
@Tag(TagNames.ONNX)
public class OnnxGruImportTest {

    private static final long SEQ = 4;
    private static final long BATCH = 2;
    private static final long INPUT = 3;
    private static final long HIDDEN = 5;
    private static final double TOLERANCE = 1e-4;

    @TempDir
    Path tempDir;

    private boolean savedTf32;
    private boolean cublasTf32;
    private boolean tritonTf32;

    @BeforeEach
    void fullFloatPrecision() {
        savedTf32 = Nd4j.getExecutioner().type() == OpExecutioner.ExecutionerType.CUDA;
        if (savedTf32) {
            cublasTf32 = Nd4j.getEnvironment().cublasTf32Enabled();
            tritonTf32 = Nd4j.getEnvironment().tritonTf32Enabled();
            Nd4j.getEnvironment().setCublasTf32Enabled(false);
            Nd4j.getEnvironment().setTritonTf32Enabled(false);
        }
    }

    @AfterEach
    void restorePrecision() {
        if (savedTf32) {
            Nd4j.getEnvironment().setCublasTf32Enabled(cublasTf32);
            Nd4j.getEnvironment().setTritonTf32Enabled(tritonTf32);
        }
    }

    @Test
    public void testForwardResetBeforeLinearWithBiasAndInitialState() throws Exception {
        assertGruImport(new GruCase("forward", false, 0).withBias().withInitialH());
    }

    @Test
    public void testForwardLinearBeforeResetWithBiasAndInitialState() throws Exception {
        assertGruImport(new GruCase("forward", true, 0).withBias().withInitialH());
    }

    /** initial_h omitted: the import must start from a zero state of shape [batch, hidden]. */
    @Test
    public void testForwardLinearBeforeResetWithoutInitialState() throws Exception {
        assertGruImport(new GruCase("forward", true, 0).withBias());
    }

    /** B omitted: all biases are zero, so both modes reduce to the bias-free equations. */
    @Test
    public void testForwardResetBeforeLinearWithoutBias() throws Exception {
        assertGruImport(new GruCase("forward", false, 0).withInitialH());
    }

    @Test
    public void testReverseResetBeforeLinear() throws Exception {
        assertGruImport(new GruCase("reverse", false, 0).withBias().withInitialH());
    }

    @Test
    public void testBidirectionalLinearBeforeReset() throws Exception {
        assertGruImport(new GruCase("bidirectional", true, 0).withBias().withInitialH());
    }

    @Test
    public void testBidirectionalResetBeforeLinear() throws Exception {
        assertGruImport(new GruCase("bidirectional", false, 0).withBias().withInitialH());
    }

    /** layout = 1 (opset 14): X [batch, seq, input], initial_h [batch, dirs, hidden], Y [batch, seq, dirs, hidden]. */
    @Test
    public void testBatchMajorLayoutLinearBeforeReset() throws Exception {
        assertGruImport(new GruCase("forward", true, 1).withBias().withInitialH());
    }

    @Test
    public void testSequenceLengthsDirectionsLayoutsAndBothModes() throws Exception {
        for (String direction : new String[]{"forward", "reverse", "bidirectional"}) {
            for (int layout : new int[]{0, 1}) {
                for (boolean mode : new boolean[]{false, true}) {
                    for (int[] lengths : new int[][]{{0, 2}, {4, 1}, {0, 0}}) {
                        GruCase c = new GruCase(direction, mode, layout).withBias().withInitialH();
                        c.lengths = Nd4j.createFromArray(lengths);
                        assertGruImport(c);
                    }
                }
            }
        }
    }

    @Test
    public void testIndependentSparseActivationParameterStreams() throws Exception {
        for (boolean mode : new boolean[]{false, true}) {
            for (int layout : new int[]{0, 1}) {
                GruCase c = new GruCase("bidirectional", mode, layout).withBias().withInitialH();
                c.activations = new String[]{"Sigmoid", "Affine", "ThresholdedRelu", "ScaledTanh"};
                c.alphas = new float[]{0.7f, 0.4f, 1.3f};
                c.betas = new float[]{-0.2f, 0.6f};
                c.lengths = Nd4j.createFromArray(3, 1);
                c.clip = 0.47f;
                assertGruImport(c);
            }
        }
    }

    @Test
    public void testClipAndAllOnnxActivations() throws Exception {
        String[] names = {"Sigmoid", "Tanh", "Relu", "Affine", "LeakyRelu", "ThresholdedRelu",
                "ScaledTanh", "HardSigmoid", "Elu", "Softsign", "Softplus"};
        for (String name : names) {
            // Both f and g are exercised with parameter defaults and with explicit alpha/beta.
            for (boolean explicit : new boolean[]{false, true}) {
                GruCase c = new GruCase("forward", false, 0).withBias().withInitialH();
                c.activations = new String[]{name, name};
                c.clip = 0.47f;
                c.lengths = Nd4j.createFromArray(3, 1);
                if (explicit) {
                    c.alphas = new float[]{0.3f, 0.7f};
                    c.betas = new float[]{0.4f, 0.6f};
                }
                assertGruImport(c);
            }
        }
        // Direction-specific activation/parameter selection must not reuse direction zero's pair.
        GruCase bidir = new GruCase("bidirectional", true, 1).withBias().withInitialH();
        bidir.activations = new String[]{"HardSigmoid", "ScaledTanh", "LeakyRelu", "Affine"};
        bidir.alphas = new float[]{0.3f, 0.8f, 0.2f, 0.6f};
        bidir.betas = new float[]{0.4f, 0.7f, 0.0f, -0.1f};
        bidir.clip = 0.47f;
        bidir.lengths = Nd4j.createFromArray(0, 2);
        assertGruImport(bidir);
    }

    @Test
    public void testZeroClipAndNanPadding() throws Exception {
        for (boolean mode : new boolean[]{false, true}) {
            GruCase c = new GruCase("bidirectional", mode, 1).withBias().withInitialH();
            c.clip = 0.0f; // ONNX Runtime rejects clip=0, so only the exact Java reference applies.
            c.lengths = Nd4j.createFromArray(0, 2);
            assertGruImport(c);
            c.clip = 0.47f;
            for (int b = 0; b < BATCH; ++b) {
                for (int t = c.lengths.getInt(b); t < SEQ; ++t) {
                    for (int k = 0; k < INPUT; ++k) c.x.putScalar(new long[]{t, b, k}, Float.NaN);
                }
            }
            assertGruImport(c);
        }
    }

    @Test
    public void testInvalidLengthsClipAndActivations() throws Exception {
        for (int[] lengths : new int[][]{{-1, 2}, {5, 2}, {2}}) {
            GruCase c = new GruCase("forward", true, 0).withBias().withInitialH();
            c.lengths = Nd4j.createFromArray(lengths);
            assertThrows(Exception.class, () -> {
                File file = saveModel(gruModel(c));
                SameDiff sd = new OnnxFrameworkImporter().runImport(file.getAbsolutePath(), c.inputs(), false, false);
                sd.output(c.inputs(), "Y", "Y_h");
            });
        }
        for (float clip : new float[]{-0.5f, Float.NaN, Float.POSITIVE_INFINITY}) {
            GruCase c = new GruCase("forward", true, 0);
            c.clip = clip;
            assertThrows(Exception.class, () -> new OnnxFrameworkImporter()
                    .runImport(saveModel(gruModel(c)).getAbsolutePath(), c.inputs(), false, false));
        }
        GruCase c = new GruCase("forward", true, 0);
        c.activations = new String[]{"NotAnActivation", "Tanh"};
        assertThrows(Exception.class, () -> new OnnxFrameworkImporter()
                .runImport(saveModel(gruModel(c)).getAbsolutePath(), c.inputs(), false, false));
    }

    @Test
    public void testNativeBackpropAritySurvivesRestoreAndOptionalLengths() throws Exception {
        for (boolean hasBias : new boolean[]{false, true}) {
            for (boolean hasLengths : new boolean[]{false, true}) {
                for (boolean linearBeforeReset : new boolean[]{false, true}) {
                    try (SameDiff sd = SameDiff.create()) {
                        SDVariable x = sd.placeHolder("X", DataType.FLOAT, SEQ, BATCH, INPUT);
                        SDVariable h = sd.placeHolder("h", DataType.FLOAT, BATCH, HIDDEN);
                        SDVariable wx = sd.placeHolder("Wx", DataType.FLOAT, INPUT, 3 * HIDDEN);
                        SDVariable wh = sd.placeHolder("Wh", DataType.FLOAT, HIDDEN, 3 * HIDDEN);
                        SDVariable b = sd.placeHolder("b", DataType.FLOAT, 3 * HIDDEN);
                        SDVariable br = hasBias ? sd.placeHolder("br", DataType.FLOAT, HIDDEN) : null;
                        SDVariable lengths = hasLengths ? sd.placeHolder("lengths", DataType.INT, BATCH) : null;
                        GRU forward = new GRU(sd, x, h, wx, wh, b, br, lengths, linearBeforeReset,
                                2, 0, -1, 0, 0, 0, 0);
                        forward.outputVariable();
                        SDVariable dy = sd.placeHolder("dY", DataType.FLOAT, SEQ, BATCH, HIDDEN);
                        List<SDVariable> gradients = forward.doDiff(java.util.Collections.singletonList(dy));
                        int nativeOutputs = hasBias ? 6 : 5;
                        assertEquals(nativeOutputs + (hasLengths ? 1 : 0), gradients.size());
                        for (int i = 0; i < nativeOutputs; i++) assertEquals(DataType.FLOAT, gradients.get(i).dataType());
                        if (hasLengths) assertEquals(DataType.INT, gradients.get(nativeOutputs).dataType());
                        GRUBp bp = (GRUBp) sd.getVariableOutputOp(gradients.get(0).name());
                        assertEquals(nativeOutputs, bp.getNumOutputs());
                        assertEquals(nativeOutputs, bp.outputVariables().length);
                        List<DataType> types = new ArrayList<>();
                        for (SDVariable input : bp.args()) types.add(input.dataType());
                        assertEquals(nativeOutputs, bp.calculateOutputDataTypes(types).size());

                        // The no-arg/array path must infer the same arity without constructor state.
                        GRUBp arrayBp = new GRUBp();
                        arrayBp.addBArgument(bp.bArgs());
                        try (INDArray scalar = Nd4j.scalar(DataType.FLOAT, 0);
                             INDArray integer = Nd4j.scalar(DataType.INT, 0)) {
                            for (int i = 0; i < nativeOutputs; i++) arrayBp.addInputArgument(scalar);
                            if (hasLengths) arrayBp.addInputArgument(integer);
                            arrayBp.addInputArgument(scalar); // upstream gradient
                            assertEquals(nativeOutputs, arrayBp.getNumOutputs());
                        }
                        try (SameDiff restored = SameDiff.fromFlatBuffers(sd.asFlatBuffers(false))) {
                            GRUBp copy = (GRUBp) restored.getVariableOutputOp(gradients.get(0).name());
                            assertEquals(bp.args().length, copy.args().length);
                            assertArrayEquals(bp.bArgs(), copy.bArgs());
                            assertEquals(nativeOutputs, copy.getNumOutputs());
                            assertEquals(nativeOutputs, copy.outputVariables().length);
                            assertEquals(nativeOutputs, copy.calculateOutputDataTypes(types).size());
                        }
                    }
                }
            }
        }
    }

    @Test
    public void testScopedGradientsAgainstOnnxEquations() throws Exception {
        for (boolean mode : new boolean[]{false, true}) {
            for (int layout : new int[]{0, 1}) {
                for (String candidate : new String[]{"ScaledTanh", "ThresholdedRelu", "Tanh"}) {
                    GruCase c = new GruCase("bidirectional", mode, layout).withBias().withInitialH();
                    c.activations = new String[]{"HardSigmoid", candidate, "HardSigmoid", candidate};
                    // Encode the same intended coefficients as independent ONNX parameter streams.
                    c.alphas = candidate.equals("Tanh") ? new float[]{0.3f, 0.25f}
                            : new float[]{0.3f, 0.15f, 0.25f, 0.15f};
                    c.betas = candidate.equals("ScaledTanh") ? new float[]{0.4f, 0.7f, 0.45f, 0.7f}
                            : new float[]{0.4f, 0.45f};
                    c.clip = candidate.equals("Tanh") ? 0.0f : 0.47f;
                    c.lengths = Nd4j.createFromArray(0, 2);
                    Map<String, INDArray> inputs = c.inputs();
                    SameDiff sd = new OnnxFrameworkImporter().runImport(saveModel(gruModel(c)).getAbsolutePath(), inputs, false, false);
                    sd.setLossVariables(sd.getVariable("Y").sum().add(sd.getVariable("Y_h").sum()));
                    List<String> names = new ArrayList<>(inputs.keySet());
                    names.remove("sequence_lens");
                    Map<String, INDArray> gradients = sd.calculateGradients(inputs, names);
                    for (String name : names) {
                        INDArray gradient = gradients.get(name);
                        assertNotNull(gradient, name + " gradient");
                        assertEquals(DataType.FLOAT, gradient.dataType());
                        INDArray canonical = c.canonicalInput(name);
                        INDArray canonicalGradient = gradient;
                        if (layout == 1 && name.equals("X")) canonicalGradient = gradient.permute(1, 0, 2).dup();
                        if (layout == 1 && name.equals("initial_h")) canonicalGradient = gradient.permute(1, 0, 2).dup();
                        // Compare all entries of all floating ONNX inputs, including all six bias blocks.
                        for (long i = 0; i < canonical.length(); ++i) {
                            double old = canonical.getDouble(i);
                            canonical.putScalar(i, old + 1e-4);
                            double plusValue = canonical.getDouble(i);
                            double plus = referenceLoss(c);
                            canonical.putScalar(i, old - 1e-4);
                            double minusValue = canonical.getDouble(i);
                            double minus = referenceLoss(c);
                            canonical.putScalar(i, old);
                            double numeric = (plus - minus) / (plusValue - minusValue);
                            double analytic = canonicalGradient.getDouble(i);
                            assertEquals(numeric, analytic, 5e-4 + 3e-3 * Math.abs(numeric),
                                    mode + "/" + layout + "/" + candidate + "/" + name + "[" + i + "]");
                        }
                    }
                }
            }
        }
    }

    @Test
    public void testNativeConfiguredViewsAndNoFlagDefaults() {
        GruCase c = new GruCase("forward", true, 0).withBias().withInitialH();
        c.lengths = Nd4j.createFromArray(99, 0, 99, 2).get(NDArrayIndex.interval(1, 2, 4));
        c.clip = 0.47f;
        c.activations = new String[]{"HardSigmoid", "ScaledTanh"};
        c.alphas = new float[]{0.3f, 0.8f};
        c.betas = new float[]{0.4f, 0.7f};
        INDArray wxOnnx = c.w.get(NDArrayIndex.point(0), NDArrayIndex.all(), NDArrayIndex.all()).dup().transpose();
        INDArray whOnnx = c.r.get(NDArrayIndex.point(0), NDArrayIndex.all(), NDArrayIndex.all()).dup().transpose();
        INDArray wx = reorderNativeWeights(wxOnnx).dup('f');
        INDArray wh = reorderNativeWeights(whOnnx).dup('f');
        INDArray bias = Nd4j.create(DataType.FLOAT, 3 * HIDDEN);
        INDArray recurrentBias = Nd4j.create(DataType.FLOAT, HIDDEN);
        for (int j = 0; j < HIDDEN; ++j) {
            bias.putScalar(j, bias(c, 0, (int) HIDDEN + j) + bias(c, 0, (int) (4 * HIDDEN) + j));
            bias.putScalar(HIDDEN + j, bias(c, 0, j) + bias(c, 0, (int) (3 * HIDDEN) + j));
            bias.putScalar(2 * HIDDEN + j, bias(c, 0, (int) (2 * HIDDEN) + j));
            recurrentBias.putScalar(j, bias(c, 0, (int) (5 * HIDDEN) + j));
        }
        INDArray h0 = c.initialH.get(NDArrayIndex.point(0), NDArrayIndex.all(), NDArrayIndex.all()).dup('f');
        INDArray parent = Nd4j.valueArrayOf(new long[]{SEQ, BATCH, 2 * HIDDEN + 1}, 17.0).castTo(DataType.FLOAT);
        INDArray output = parent.get(NDArrayIndex.all(), NDArrayIndex.all(), NDArrayIndex.interval(1, 2, 2 * HIDDEN + 1));
        GRU op = new GRU(c.x.dup('f'), h0, wx, wh, bias, recurrentBias, c.lengths,
                true, 7, 6, c.clip, 0.3, 0.4, 0.8, 0.7);
        op.addOutputArgument(output);
        Nd4j.exec(op);
        assertClose(referenceGru(c)[0].reshape(SEQ, BATCH, HIDDEN), output, "native F-order/offset/stepped output");
        for (int t = 0; t < SEQ; ++t) for (int b = 0; b < BATCH; ++b)
            for (int j = 0; j <= 2 * HIDDEN; j += 2) assertEquals(17.0, parent.getDouble(t, b, j), 0.0);
        GRU legacy = new GRU(c.x, h0, wx, wh, bias);
        GRU defaults = new GRU(c.x, h0, wx, wh, bias, null, null, true, 2, 0, -1, 0, 0, 0, 0);
        assertEquals(0, defaults.numIArguments());
        assertEquals(0, defaults.numTArguments());
        assertClose(Nd4j.exec(legacy)[0], Nd4j.exec(defaults)[0], "unchanged no-option math");
    }

    private static INDArray reorderNativeWeights(INDArray onnx) {
        return Nd4j.concat(1,
                onnx.get(NDArrayIndex.all(), NDArrayIndex.interval(HIDDEN, 2 * HIDDEN)),
                onnx.get(NDArrayIndex.all(), NDArrayIndex.interval(0, HIDDEN)),
                onnx.get(NDArrayIndex.all(), NDArrayIndex.interval(2 * HIDDEN, 3 * HIDDEN)));
    }

    // ------------------------------------------------------------------ cases

    private static final class GruCase {
        final String direction;
        final boolean linearBeforeReset;
        final int layout;
        final int directions;
        boolean hasBias;
        boolean hasInitialH;
        Float clip;
        INDArray lengths;
        String[] activations;
        float[] alphas;
        float[] betas;

        INDArray canonicalInput(String name) {
            switch (name) {
                case "X": return x;
                case "W": return w;
                case "R": return r;
                case "B": return b;
                case "initial_h": return initialH;
                default: throw new IllegalArgumentException(name);
            }
        }

        final INDArray x;        // [seq, batch, input] (layout 0)
        final INDArray w;        // [dirs, 3h, input]
        final INDArray r;        // [dirs, 3h, hidden]
        final INDArray b;        // [dirs, 6h]
        final INDArray initialH; // [dirs, batch, hidden] (layout 0)

        GruCase(String direction, boolean linearBeforeReset, int layout) {
            this.direction = direction;
            this.linearBeforeReset = linearBeforeReset;
            this.layout = layout;
            this.directions = "bidirectional".equals(direction) ? 2 : 1;
            this.x = patterned(0.3, 0.9, SEQ, BATCH, INPUT);
            this.w = patterned(1.1, 0.45, directions, 3 * HIDDEN, INPUT);
            this.r = patterned(2.3, 0.4, directions, 3 * HIDDEN, HIDDEN);
            this.b = patterned(0.7, 0.35, directions, 6 * HIDDEN);
            this.initialH = patterned(1.9, 0.6, directions, BATCH, HIDDEN);
        }

        GruCase withBias() {
            hasBias = true;
            return this;
        }

        GruCase withInitialH() {
            hasInitialH = true;
            return this;
        }

        INDArray xInput(int inputLayout) {
            return inputLayout == 1 ? x.permute(1, 0, 2).dup() : x;
        }

        INDArray initialHInput(int inputLayout) {
            return inputLayout == 1 ? initialH.permute(1, 0, 2).dup() : initialH;
        }

        Map<String, INDArray> inputs() {
            return inputs(layout);
        }

        /** The graph inputs of this GRU expressed in {@code inputLayout} (0: sequence-major, 1: batch-major). */
        Map<String, INDArray> inputs(int inputLayout) {
            Map<String, INDArray> inputs = new LinkedHashMap<>();
            inputs.put("X", xInput(inputLayout));
            inputs.put("W", w);
            inputs.put("R", r);
            if (lengths != null) inputs.put("sequence_lens", lengths);
            if (hasBias) {
                inputs.put("B", b);
            }
            if (hasInitialH) {
                inputs.put("initial_h", initialHInput(inputLayout));
            }
            return inputs;
        }
    }

    // ------------------------------------------------------------------ model

    private static Onnx.ModelProto gruModel(GruCase c) {
        return gruModel(c, c.layout);
    }

    /** The GRU of {@code c} with its tensors in {@code layout} (opset 14 when the layout attribute is set). */
    private static Onnx.ModelProto gruModel(GruCase c, int layout) {
        Onnx.NodeProto.Builder node = Onnx.NodeProto.newBuilder()
                .setOpType("GRU").setName("gru")
                .addInput("X").addInput("W").addInput("R")
                .addInput(c.hasBias ? "B" : "")
                .addInput(c.lengths != null ? "sequence_lens" : "")
                .addInput(c.hasInitialH ? "initial_h" : "")
                .addOutput("Y").addOutput("Y_h")
                .addAttribute(intAttr("hidden_size", HIDDEN))
                .addAttribute(intAttr("linear_before_reset", c.linearBeforeReset ? 1 : 0))
                .addAttribute(stringAttr("direction", c.direction));
        if (layout != 0) {
            node.addAttribute(intAttr("layout", layout));
        }
        if (c.clip != null) {
            node.addAttribute(floatAttr("clip", c.clip));
        }
        if (c.activations != null) {
            Onnx.AttributeProto.Builder a = Onnx.AttributeProto.newBuilder().setName("activations")
                    .setType(Onnx.AttributeProto.AttributeType.STRINGS);
            for (String value : c.activations) a.addStrings(org.nd4j.shade.protobuf.ByteString.copyFromUtf8(value));
            node.addAttribute(a);
        }
        if (c.alphas != null) node.addAttribute(floatListAttribute("activation_alpha", c.alphas));
        if (c.betas != null) node.addAttribute(floatListAttribute("activation_beta", c.betas));

        Onnx.GraphProto.Builder graph = Onnx.GraphProto.newBuilder()
                .setName("gru_import")
                .addNode(node.build());
        for (Map.Entry<String, INDArray> input : c.inputs(layout).entrySet()) {
            graph.addInput(makeValueInfo(input.getKey(), input.getValue().dataType(), input.getValue().shape()));
        }
        graph.addOutput(makeValueInfo("Y", DataType.FLOAT, null));
        graph.addOutput(makeValueInfo("Y_h", DataType.FLOAT, null));

        return Onnx.ModelProto.newBuilder()
                .setIrVersion(7)
                .setGraph(graph.build())
                // layout is an opset-14 attribute
                .addOpsetImport(Onnx.OperatorSetIdProto.newBuilder().setDomain("")
                        .setVersion(layout != 0 ? 14 : DEFAULT_OPSET))
                .build();
    }

    private static Onnx.AttributeProto floatListAttribute(String name, float[] values) {
        Onnx.AttributeProto.Builder a = Onnx.AttributeProto.newBuilder().setName(name)
                .setType(Onnx.AttributeProto.AttributeType.FLOATS);
        for (float value : values) a.addFloats(value);
        return a.build();
    }

    private File saveModel(Onnx.ModelProto model) throws Exception {
        File modelFile = Files.createTempFile(tempDir, "gru", ".onnx").toFile();
        Files.write(modelFile.toPath(), model.toByteArray());
        return modelFile;
    }

    // -------------------------------------------------------------- reference

    private static double sigmoid(double v) {
        return 1.0 / (1.0 + Math.exp(-v));
    }

    /**
     * ONNX GRU equations, gate order [z, r, h], B = [Wbz, Wbr, Wbh, Rbz, Rbr, Rbh]. Direction 0 of a bidirectional
     * GRU (and "forward") runs t = 0..seq-1, direction 1 (and "reverse") runs t = seq-1..0.
     *
     * @return {Y [seq, dirs, batch, hidden], Y_h [dirs, batch, hidden]} in layout 0
     */
    private static INDArray[] referenceGru(GruCase c) {
        double[][] values = referenceValues(c);
        return new INDArray[]{Nd4j.createFromArray(values[0]).castTo(DataType.FLOAT).reshape(SEQ, c.directions, BATCH, HIDDEN),
                Nd4j.createFromArray(values[1]).castTo(DataType.FLOAT).reshape(c.directions, BATCH, HIDDEN)};
    }

    private static double referenceLoss(GruCase c) {
        double loss = 0;
        for (double[] values : referenceValues(c)) for (double value : values) loss += value;
        return loss;
    }

    private static double[][] referenceValues(GruCase c) {
        int seq = (int) SEQ, batch = (int) BATCH, in = (int) INPUT, h = (int) HIDDEN;
        double[][][][] y = new double[seq][c.directions][batch][h];
        double[][][] yH = new double[c.directions][batch][h];
        // One bulk host snapshot per tensor; the finite-difference oracle is pure Java double math.
        // This avoids per-element GPU sync and output allocation for every perturbed scalar.
        float[] xData = c.x.data().asFloat();
        float[] wData = c.w.data().asFloat();
        float[] rData = c.r.data().asFloat();
        float[] bData = c.hasBias ? c.b.data().asFloat() : new float[c.directions * 6 * h];
        float[] hData = c.hasInitialH ? c.initialH.data().asFloat() : new float[c.directions * batch * h];

        for (int d = 0; d < c.directions; d++) {
            boolean reverse = "reverse".equals(c.direction) || d == 1;
            double[][] state = new double[batch][h];
            for (int bi = 0; bi < batch; bi++) {
                for (int j = 0; j < h; j++) {
                    state[bi][j] = hData[(d * batch + bi) * h + j];
                }
            }
            for (int step = 0; step < seq; step++) {
                double[][] next = new double[batch][h];
                for (int bi = 0; bi < batch; bi++) {
                    int length = c.lengths == null ? seq : c.lengths.getInt(bi);
                    if (step >= length) {
                        next[bi] = state[bi].clone();
                        continue;
                    }
                    int t = reverse ? length - 1 - step : step;
                    double[] z = new double[h];
                    double[] rGate = new double[h];
                    for (int j = 0; j < h; j++) {
                        z[j] = activate(c, 2 * d, inputTerm(xData, wData, d, t, bi, j) + recurrentTerm(rData, d, state[bi], j)
                                + bData[d * 6 * h + j] + bData[d * 6 * h + 3 * h + j]);
                        rGate[j] = activate(c, 2 * d, inputTerm(xData, wData, d, t, bi, h + j) + recurrentTerm(rData, d, state[bi], h + j)
                                + bData[d * 6 * h + h + j] + bData[d * 6 * h + 4 * h + j]);
                    }
                    for (int j = 0; j < h; j++) {
                        double candidate;
                        if (c.linearBeforeReset) {
                            candidate = activate(c, 2 * d + 1, inputTerm(xData, wData, d, t, bi, 2 * h + j) + bData[d * 6 * h + 2 * h + j]
                                    + rGate[j] * (recurrentTerm(rData, d, state[bi], 2 * h + j) + bData[d * 6 * h + 5 * h + j]));
                        } else {
                            double[] resetState = new double[h];
                            for (int k = 0; k < h; k++) {
                                resetState[k] = rGate[k] * state[bi][k];
                            }
                            candidate = activate(c, 2 * d + 1, inputTerm(xData, wData, d, t, bi, 2 * h + j) + bData[d * 6 * h + 2 * h + j]
                                    + recurrentTerm(rData, d, resetState, 2 * h + j) + bData[d * 6 * h + 5 * h + j]);
                        }
                        next[bi][j] = (1.0 - z[j]) * candidate + z[j] * state[bi][j];
                    }
                    y[t][d][bi] = next[bi].clone();
                }
                state = next;
            }
            for (int bi = 0; bi < batch; bi++) {
                yH[d][bi] = c.lengths != null && c.lengths.getInt(bi) == 0 ? new double[h] : state[bi].clone();
            }
        }

        double[] yArr = new double[seq * c.directions * batch * h];
        double[] yHArr = new double[c.directions * batch * h];
        for (int t = 0; t < seq; t++) {
            for (int d = 0; d < c.directions; d++) {
                for (int bi = 0; bi < batch; bi++) {
                    for (int j = 0; j < h; j++) {
                        yArr[((t * c.directions + d) * batch + bi) * h + j] = y[t][d][bi][j];
                        if (t == 0) {
                            yHArr[(d * batch + bi) * h + j] = yH[d][bi][j];
                        }
                    }
                }
            }
        }
        return new double[][]{yArr, yHArr};
    }

    private static double activate(GruCase c, int index, double v) {
        if (c.clip != null) v = Math.max(-c.clip, Math.min(c.clip, v));
        String name = c.activations == null ? (index % 2 == 0 ? "Sigmoid" : "Tanh") : c.activations[index];
        double defaultAlpha = name.equals("LeakyRelu") ? 0.01 : name.equals("HardSigmoid") ? 0.2 : 1.0;
        double defaultBeta = name.equals("HardSigmoid") ? 0.5 : name.equals("ScaledTanh") ? 1.0 : 0.0;
        int alphaIndex = activationParameterIndex(c, index, true);
        int betaIndex = activationParameterIndex(c, index, false);
        double a = c.alphas == null || alphaIndex < 0 || alphaIndex >= c.alphas.length
                ? defaultAlpha : c.alphas[alphaIndex];
        double b = c.betas == null || betaIndex < 0 || betaIndex >= c.betas.length
                ? defaultBeta : c.betas[betaIndex];
        switch (name) {
            case "Sigmoid": return sigmoid(v);
            case "Tanh": return Math.tanh(v);
            case "Relu": return Math.max(0, v);
            case "Affine": return a * v + b;
            case "LeakyRelu": return v >= 0 ? v : a * v;
            case "ThresholdedRelu": return v > a ? v : 0;
            case "ScaledTanh": return a * Math.tanh(b * v);
            case "HardSigmoid": return Math.max(0, Math.min(1, a * v + b));
            case "Elu": return v >= 0 ? v : a * Math.expm1(v);
            case "Softsign": return v / (1 + Math.abs(v));
            case "Softplus": return Math.log1p(Math.exp(v));
            default: throw new IllegalArgumentException(name);
        }
    }

    /** Count only preceding consumers; the equation oracle has its own name-based parameter mapping. */
    private static int activationParameterIndex(GruCase c, int index, boolean alpha) {
        int cursor = -1;
        for (int i = 0; i <= index; i++) {
            String name = c.activations == null ? (i % 2 == 0 ? "Sigmoid" : "Tanh") : c.activations[i];
            boolean used = alpha
                    ? Arrays.asList("Affine", "LeakyRelu", "ThresholdedRelu", "ScaledTanh", "HardSigmoid", "Elu").contains(name)
                    : Arrays.asList("Affine", "ScaledTanh", "HardSigmoid").contains(name);
            if (used) cursor++;
            if (i == index && !used) return -1;
        }
        return cursor;
    }

    /**
     * ONNX Runtime's CPU RNN activation table (rnn_helpers.cc NameToArgDefaultsMap) omits
     * Affine, ScaledTanh, and ThresholdedRelu, silently defaulting their omitted alpha/beta
     * parameters to 0.0f instead of the ONNX operator spec default 1.0f. SameDiff is still
     * checked against the ONNX equation oracle above; skip only the ORT cross-check when
     * those activations rely on omitted defaults.
     */
    private static boolean usesOrtMissingActivationDefaults(GruCase c) {
        if (c.activations == null) return false;
        for (int i = 0; i < c.activations.length; i++) {
            String name = c.activations[i];
            if ("Affine".equals(name) || "ScaledTanh".equals(name)) {
                int ai = activationParameterIndex(c, i, true);
                int bi = activationParameterIndex(c, i, false);
                if (c.alphas == null || ai >= c.alphas.length || c.betas == null || bi >= c.betas.length) {
                    return true;
                }
            } else if ("ThresholdedRelu".equals(name)) {
                int ai = activationParameterIndex(c, i, true);
                if (c.alphas == null || ai >= c.alphas.length) {
                    return true;
                }
            }
        }
        return false;
    }

    /** x[t, b, :] . W[d, row, :] */
    private static double inputTerm(float[] x, float[] w, int d, int t, int bi, int row) {
        double sum = 0.0;
        for (int k = 0; k < INPUT; k++) {
            sum += (double) x[(int) ((t * BATCH + bi) * INPUT + k)] * w[(int) ((d * 3 * HIDDEN + row) * INPUT + k)];
        }
        return sum;
    }

    /** state . R[d, row, :] */
    private static double recurrentTerm(float[] r, int d, double[] state, int row) {
        double sum = 0.0;
        for (int k = 0; k < HIDDEN; k++) {
            sum += state[k] * r[(int) ((d * 3 * HIDDEN + row) * HIDDEN + k)];
        }
        return sum;
    }

    private static double bias(GruCase c, int d, int index) {
        return c.hasBias ? c.b.getDouble(d, index) : 0.0;
    }

    // ------------------------------------------------------------- assertion

    private void assertGruImport(GruCase c) throws Exception {
        INDArray[] reference = referenceGru(c);
        INDArray expectedY = c.layout == 1 ? reference[0].permute(2, 0, 1, 3).dup() : reference[0];
        INDArray expectedYH = c.layout == 1 ? reference[1].permute(1, 0, 2).dup() : reference[1];

        Map<String, INDArray> inputs = c.inputs();
        File modelFile = saveModel(gruModel(c));
        Nd4j.getExecutioner().commit();

        SameDiff sd = new OnnxFrameworkImporter().runImport(modelFile.getAbsolutePath(), inputs, false, false);
        Map<String, INDArray> actual = sd.output(inputs, "Y", "Y_h");
        assertClose(expectedY, actual.get("Y"), "imported Y");
        assertClose(expectedYH, actual.get("Y_h"), "imported Y_h");
        assertEquals(DataType.FLOAT, actual.get("Y").dataType());
        assertEquals(DataType.FLOAT, actual.get("Y_h").dataType());
        if (c.clip != null && c.clip == 0.0f) return; // Unsupported by ORT (requires clip > 0).
        if (usesOrtMissingActivationDefaults(c)) return; // ORT rnn_helpers.cc defaults Affine/ScaledTanh/ThresholdedRelu to 0.0f instead of ONNX spec 1.0f.

        // ONNX Runtime's CPU GRU kernel only takes layout 0: a batch-major case runs ORT on the same GRU in layout 0
        // (the identical recurrence over the transposed X / initial_h) and transposes its outputs back.
        boolean batchMajor = c.layout == 1;
        File ortModelFile = batchMajor ? saveModel(gruModel(c, 0)) : modelFile;
        Map<String, INDArray> ortInputs = batchMajor ? c.inputs(0) : inputs;
        Map<String, INDArray> ort;
        try (OnnxRuntimeRunner runner = OnnxRuntimeRunner.builder()
                .modelUri(ortModelFile.getAbsolutePath())
                .build()) {
            ort = runner.exec(ortInputs);
        }
        INDArray ortY = ort.get("Y");
        INDArray ortYH = ort.get("Y_h");
        assertNotNull(ortY, "ONNX Runtime Y missing");
        assertNotNull(ortYH, "ONNX Runtime Y_h missing");
        if (batchMajor) {
            // Y [seq, dirs, batch, hidden] -> [batch, seq, dirs, hidden]; Y_h [dirs, batch, hidden] -> [batch, dirs, hidden]
            ortY = ortY.permute(2, 0, 1, 3).dup();
            ortYH = ortYH.permute(1, 0, 2).dup();
        }
        assertClose(expectedY, ortY, "ONNX Runtime Y");
        assertClose(expectedYH, ortYH, "ONNX Runtime Y_h");
    }

    private static void assertClose(INDArray expected, INDArray actual, String what) {
        assertNotNull(actual, what + " missing");
        assertArrayEquals(expected.shape(), actual.shape(), what + " shape");
        INDArray actualFloat = actual.castTo(DataType.FLOAT);
        List<String> mismatches = new ArrayList<>();
        for (long i = 0; i < expected.length(); i++) {
            double e = expected.getDouble(i);
            double a = actualFloat.getDouble(i);
            if (!(Math.abs(e - a) <= TOLERANCE)) {
                mismatches.add("[" + i + "] expected " + e + " got " + a);
            }
        }
        assertTrue(mismatches.isEmpty(), what + " values differ: " + mismatches);
    }

    /** Deterministic sign-mixed float tensor: scale * sin(0.61 i + phase) in row-major order. */
    private static INDArray patterned(double phase, double scale, long... shape) {
        long length = 1;
        for (long dim : shape) {
            length *= dim;
        }
        float[] values = new float[(int) length];
        for (int i = 0; i < values.length; i++) {
            values[i] = (float) (scale * Math.sin(0.61 * i + phase));
        }
        return Nd4j.createFromArray(values).reshape(shape);
    }
}
