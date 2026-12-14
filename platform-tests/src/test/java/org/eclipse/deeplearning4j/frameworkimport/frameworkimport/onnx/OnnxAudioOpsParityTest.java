/*
 *  ******************************************************************************
 *  *
 *  * This program and the accompanying materials are made available under the
 *  * terms of the Apache License, Version 2.0 which is available at
 *  * https://www.apache.org/licenses/LICENSE-2.0.
 *  *
 *  * See the NOTICE file distributed with this work for additional
 *  * information regarding copyright ownership.
 *  * SPDX-License-Identifier: Apache-2.0
 *  ******************************************************************************
 */

package org.eclipse.deeplearning4j.frameworkimport.frameworkimport.onnx;

import onnx.Onnx;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.common.tests.tags.TagNames;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.onnx.OnnxTensorUtils;
import org.nd4j.onnxruntime.runner.OnnxRuntimeRunner;
import org.nd4j.samediff.frameworkimport.onnx.importer.OnnxFrameworkImporter;

import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Arrays;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

import static org.eclipse.deeplearning4j.frameworkimport.frameworkimport.onnx.OnnxOpTestHelper.DEFAULT_DOMAIN;
import static org.eclipse.deeplearning4j.frameworkimport.frameworkimport.onnx.OnnxOpTestHelper.InputSpec;
import static org.eclipse.deeplearning4j.frameworkimport.frameworkimport.onnx.OnnxOpTestHelper.OutputSpec;
import static org.eclipse.deeplearning4j.frameworkimport.frameworkimport.onnx.OnnxOpTestHelper.floatAttr;
import static org.eclipse.deeplearning4j.frameworkimport.frameworkimport.onnx.OnnxOpTestHelper.intAttr;
import static org.eclipse.deeplearning4j.frameworkimport.frameworkimport.onnx.OnnxOpTestHelper.intsAttr;
import static org.eclipse.deeplearning4j.frameworkimport.frameworkimport.onnx.OnnxOpTestHelper.stringAttr;
import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * ONNX Runtime parity tests for audio/TTS operator imports required by Kokoro-82M ONNX models
 * (1D/depthwise/grouped ConvTranspose, 3D dynamic InstanceNormalization, 3D dynamic Resize,
 * dynamic Pad with reflect/edge modes, CumSum, LayerNormalization epsilon, Mod fmod,
 * ConvInteger 1D, MatMulNBits 4-bit, and STFT).
 */
@Tag(TagNames.ONNX)
public class OnnxAudioOpsParityTest {

    @TempDir
    Path tempDir;

    private static InputSpec dynIn(String name, DataType dt, long... shape) {
        return InputSpec.graphInput(name, dt, shape, null);
    }

    private static InputSpec constIn(String name, INDArray arr) {
        return InputSpec.constantInput(name, arr.dataType(), arr.shape(), arr);
    }

    private static Onnx.ValueInfoProto makeSymbolicValueInfo(String name, DataType dt, long[] shape) {
        int elemType;
        switch (dt) {
            case FLOAT: elemType = Onnx.TensorProto.DataType.FLOAT_VALUE; break;
            case DOUBLE: elemType = Onnx.TensorProto.DataType.DOUBLE_VALUE; break;
            case INT: elemType = Onnx.TensorProto.DataType.INT32_VALUE; break;
            case LONG: elemType = Onnx.TensorProto.DataType.INT64_VALUE; break;
            case UBYTE: elemType = Onnx.TensorProto.DataType.UINT8_VALUE; break;
            case BYTE: elemType = Onnx.TensorProto.DataType.INT8_VALUE; break;
            case BOOL: elemType = Onnx.TensorProto.DataType.BOOL_VALUE; break;
            default: throw new IllegalArgumentException("Unsupported dtype: " + dt);
        }
        Onnx.TypeProto.Tensor.Builder tb = Onnx.TypeProto.Tensor.newBuilder().setElemType(elemType);
        if (shape != null) {
            Onnx.TensorShapeProto.Builder sb = Onnx.TensorShapeProto.newBuilder();
            for (int i = 0; i < shape.length; i++) {
                if (shape[i] < 0) {
                    sb.addDim(Onnx.TensorShapeProto.Dimension.newBuilder().setDimParam("d_" + name + "_" + i));
                } else {
                    sb.addDim(Onnx.TensorShapeProto.Dimension.newBuilder().setDimValue(shape[i]));
                }
            }
            tb.setShape(sb);
        }
        return Onnx.ValueInfoProto.newBuilder()
                .setName(name)
                .setType(Onnx.TypeProto.newBuilder().setTensorType(tb))
                .build();
    }

    private static Onnx.ModelProto buildSingleOpModel(
            String opType,
            List<InputSpec> inputs,
            List<OutputSpec> outputs,
            Map<String, Onnx.AttributeProto> attributes,
            int opsetVersion,
            String domain) {
        Onnx.GraphProto.Builder gb = Onnx.GraphProto.newBuilder().setName("test_" + opType);
        Onnx.NodeProto.Builder nb = Onnx.NodeProto.newBuilder().setOpType(opType).setName(opType + "_0");
        if (domain != null && !domain.isEmpty()) {
            nb.setDomain(domain);
        }
        for (InputSpec input : inputs) {
            nb.addInput(input.name);
            if (input.initializer != null) {
                gb.addInitializer(OnnxTensorUtils.toTensorProto(input.initializer, input.name));
            } else if (!input.name.isEmpty()) {
                gb.addInput(makeSymbolicValueInfo(input.name, input.dataType, input.shape));
            }
        }
        for (OutputSpec output : outputs) {
            nb.addOutput(output.name);
            gb.addOutput(makeSymbolicValueInfo(output.name, output.dataType, output.shape));
        }
        if (attributes != null) {
            for (Onnx.AttributeProto attr : attributes.values()) {
                nb.addAttribute(attr);
            }
        }
        gb.addNode(nb);
        Onnx.ModelProto.Builder mb = Onnx.ModelProto.newBuilder()
                .setIrVersion(9)
                .setGraph(gb)
                .addOpsetImport(Onnx.OperatorSetIdProto.newBuilder()
                        .setDomain(domain != null ? domain : "")
                        .setVersion(opsetVersion));
        if (domain != null && !domain.isEmpty()) {
            mb.addOpsetImport(Onnx.OperatorSetIdProto.newBuilder().setDomain("").setVersion(17));
        }
        return mb.build();
    }

    private void assertParityWithOrt(String tag, Onnx.ModelProto model, Map<String, INDArray> feed,
                                     String outputName, double tol) throws Exception {
        Path onnxFile = tempDir.resolve(tag + ".onnx");
        Files.write(onnxFile, model.toByteArray());

        Nd4j.getExecutioner().commit();
        INDArray expected;
        try (OnnxRuntimeRunner runner = OnnxRuntimeRunner.builder()
                .modelUri(onnxFile.toAbsolutePath().toString())
                .build()) {
            Map<String, INDArray> ortOut = runner.exec(feed);
            expected = ortOut.get(outputName).dup();
        }

        OnnxFrameworkImporter importer = new OnnxFrameworkImporter();
        try (SameDiff sd = importer.runImport(onnxFile.toAbsolutePath().toString(),
                Collections.emptyMap(), false, false)) {
            Map<String, INDArray> sdOut = sd.output(feed, outputName);
            INDArray actual = sdOut.get(outputName);

            assertArrayEquals(expected.shape(), actual.shape(),
                    tag + " shape mismatch: expected=" + Arrays.toString(expected.shape())
                            + " actual=" + Arrays.toString(actual.shape()));
            INDArray expF = expected.castTo(DataType.DOUBLE);
            INDArray actF = actual.castTo(DataType.DOUBLE);
            double maxDiff = expF.sub(actF).amaxNumber().doubleValue();
            assertTrue(maxDiff <= tol,
                    tag + " max abs diff " + maxDiff + " exceeds tolerance " + tol);
        } finally {
            expected.close();
        }
    }

    @Test
    void testConvTranspose1DStandardWithAndWithoutBias() throws Exception {
        Nd4j.getRandom().setSeed(42);
        INDArray x = Nd4j.randn(DataType.FLOAT, 1, 6, 7);
        INDArray w = Nd4j.randn(DataType.FLOAT, 6, 4, 5);
        INDArray b = Nd4j.randn(DataType.FLOAT, 4);

        Map<String, Onnx.AttributeProto> attrs = new LinkedHashMap<>();
        attrs.put("strides", intsAttr("strides", 3));
        attrs.put("pads", intsAttr("pads", 1, 1));
        attrs.put("dilations", intsAttr("dilations", 1));
        attrs.put("kernel_shape", intsAttr("kernel_shape", 5));
        attrs.put("group", intAttr("group", 1));

        Onnx.ModelProto withBias = buildSingleOpModel("ConvTranspose",
                List.of(dynIn("X", DataType.FLOAT, 1, 6, -1), constIn("W", w), constIn("B", b)),
                List.of(new OutputSpec("Y", DataType.FLOAT, new long[]{1, 4, -1})),
                attrs, 17, DEFAULT_DOMAIN);
        assertParityWithOrt("convtranspose1d_bias", withBias, Map.of("X", x), "Y", 1e-4);

        Onnx.ModelProto noBias = buildSingleOpModel("ConvTranspose",
                List.of(dynIn("X", DataType.FLOAT, 1, 6, -1), constIn("W", w)),
                List.of(new OutputSpec("Y", DataType.FLOAT, new long[]{1, 4, -1})),
                attrs, 17, DEFAULT_DOMAIN);
        assertParityWithOrt("convtranspose1d_nobias", noBias, Map.of("X", x), "Y", 1e-4);
    }

    @Test
    void testConvTranspose1DDepthwiseWithOutputPadding() throws Exception {
        Nd4j.getRandom().setSeed(43);
        int channels = 16;
        INDArray x = Nd4j.randn(DataType.FLOAT, 1, channels, 11);
        INDArray w = Nd4j.randn(DataType.FLOAT, channels, 1, 3);
        INDArray b = Nd4j.randn(DataType.FLOAT, channels);

        Map<String, Onnx.AttributeProto> attrs = new LinkedHashMap<>();
        attrs.put("strides", intsAttr("strides", 2));
        attrs.put("pads", intsAttr("pads", 1, 1));
        attrs.put("output_padding", intsAttr("output_padding", 1));
        attrs.put("dilations", intsAttr("dilations", 1));
        attrs.put("kernel_shape", intsAttr("kernel_shape", 3));
        attrs.put("group", intAttr("group", channels));

        Onnx.ModelProto model = buildSingleOpModel("ConvTranspose",
                List.of(dynIn("X", DataType.FLOAT, 1, channels, -1), constIn("W", w), constIn("B", b)),
                List.of(new OutputSpec("Y", DataType.FLOAT, new long[]{1, channels, -1})),
                attrs, 17, DEFAULT_DOMAIN);
        assertParityWithOrt("convtranspose1d_depthwise", model, Map.of("X", x), "Y", 1e-4);
    }

    @Test
    void testConvTranspose1DGrouped() throws Exception {
        Nd4j.getRandom().setSeed(44);
        INDArray x = Nd4j.randn(DataType.FLOAT, 1, 8, 9);
        INDArray w = Nd4j.randn(DataType.FLOAT, 8, 3, 3);
        INDArray b = Nd4j.randn(DataType.FLOAT, 12);

        Map<String, Onnx.AttributeProto> attrs = new LinkedHashMap<>();
        attrs.put("strides", intsAttr("strides", 2));
        attrs.put("pads", intsAttr("pads", 1, 1));
        attrs.put("output_padding", intsAttr("output_padding", 1));
        attrs.put("dilations", intsAttr("dilations", 1));
        attrs.put("kernel_shape", intsAttr("kernel_shape", 3));
        attrs.put("group", intAttr("group", 4));

        Onnx.ModelProto model = buildSingleOpModel("ConvTranspose",
                List.of(dynIn("X", DataType.FLOAT, 1, 8, -1), constIn("W", w), constIn("B", b)),
                List.of(new OutputSpec("Y", DataType.FLOAT, new long[]{1, 12, -1})),
                attrs, 17, DEFAULT_DOMAIN);
        assertParityWithOrt("convtranspose1d_grouped", model, Map.of("X", x), "Y", 1e-4);
    }

    @Test
    void testInstanceNormalization3DDynamic() throws Exception {
        Nd4j.getRandom().setSeed(45);
        INDArray x = Nd4j.randn(DataType.FLOAT, 2, 8, 17);
        INDArray scale = Nd4j.randn(DataType.FLOAT, 8);
        INDArray bias = Nd4j.randn(DataType.FLOAT, 8);

        Map<String, Onnx.AttributeProto> attrs = Map.of("epsilon", floatAttr("epsilon", 1e-5f));
        Onnx.ModelProto model = buildSingleOpModel("InstanceNormalization",
                List.of(dynIn("X", DataType.FLOAT, -1, 8, -1), constIn("scale", scale), constIn("B", bias)),
                List.of(new OutputSpec("Y", DataType.FLOAT, new long[]{-1, 8, -1})),
                attrs, 17, DEFAULT_DOMAIN);
        assertParityWithOrt("instancenorm_3d", model, Map.of("X", x), "Y", 1e-4);
    }

    @Test
    void testResize3DNearestAndLinearDynamic() throws Exception {
        Nd4j.getRandom().setSeed(46);
        INDArray x = Nd4j.randn(DataType.FLOAT, 1, 4, 15);
        InputSpec emptyRoi = dynIn("", DataType.FLOAT);

        // 1) Nearest upsample (asymmetric + floor)
        Map<String, Onnx.AttributeProto> nearestAttrs = new LinkedHashMap<>();
        nearestAttrs.put("mode", stringAttr("mode", "nearest"));
        nearestAttrs.put("coordinate_transformation_mode", stringAttr("coordinate_transformation_mode", "asymmetric"));
        nearestAttrs.put("nearest_mode", stringAttr("nearest_mode", "floor"));
        Onnx.ModelProto nearestModel = buildSingleOpModel("Resize",
                List.of(dynIn("X", DataType.FLOAT, 1, 4, -1), emptyRoi,
                        constIn("scales", Nd4j.createFromArray(1.0f, 1.0f, 2.0f))),
                List.of(new OutputSpec("Y", DataType.FLOAT, new long[]{1, 4, -1})),
                nearestAttrs, 17, DEFAULT_DOMAIN);
        assertParityWithOrt("resize3d_nearest", nearestModel, Map.of("X", x), "Y", 1e-5);

        // 2) Linear upsample (half_pixel)
        Map<String, Onnx.AttributeProto> linearAttrs = new LinkedHashMap<>();
        linearAttrs.put("mode", stringAttr("mode", "linear"));
        linearAttrs.put("coordinate_transformation_mode", stringAttr("coordinate_transformation_mode", "half_pixel"));
        Onnx.ModelProto linearUp = buildSingleOpModel("Resize",
                List.of(dynIn("X", DataType.FLOAT, 1, 4, -1), emptyRoi,
                        constIn("scales", Nd4j.createFromArray(1.0f, 1.0f, 10.0f))),
                List.of(new OutputSpec("Y", DataType.FLOAT, new long[]{1, 4, -1})),
                linearAttrs, 17, DEFAULT_DOMAIN);
        assertParityWithOrt("resize3d_linear_up", linearUp, Map.of("X", x), "Y", 1e-4);

        // 3) Linear downsample (half_pixel)
        INDArray xLong = Nd4j.randn(DataType.FLOAT, 1, 9, 300);
        Onnx.ModelProto linearDown = buildSingleOpModel("Resize",
                List.of(dynIn("X", DataType.FLOAT, 1, 9, -1), emptyRoi,
                        constIn("scales", Nd4j.createFromArray(1.0f, 1.0f, 1.0f / 30.0f))),
                List.of(new OutputSpec("Y", DataType.FLOAT, new long[]{1, 9, -1})),
                linearAttrs, 17, DEFAULT_DOMAIN);
        assertParityWithOrt("resize3d_linear_down", linearDown, Map.of("X", xLong), "Y", 1e-4);
    }

    @Test
    void testPad3DDynamicReflectAndEdge() throws Exception {
        Nd4j.getRandom().setSeed(47);
        INDArray x = Nd4j.randn(DataType.FLOAT, 1, 3, 12);

        Onnx.ModelProto reflectModel = buildSingleOpModel("Pad",
                List.of(dynIn("X", DataType.FLOAT, -1, -1, -1),
                        constIn("pads", Nd4j.createFromArray(0L, 0L, 4L, 0L, 0L, 4L))),
                List.of(new OutputSpec("Y", DataType.FLOAT, new long[]{-1, -1, -1})),
                Map.of("mode", stringAttr("mode", "reflect")), 17, DEFAULT_DOMAIN);
        assertParityWithOrt("pad3d_reflect", reflectModel, Map.of("X", x), "Y", 1e-5);

        Onnx.ModelProto edgeModel = buildSingleOpModel("Pad",
                List.of(dynIn("X", DataType.FLOAT, -1, -1, -1),
                        constIn("pads", Nd4j.createFromArray(0L, 0L, 3L, 0L, 0L, 2L))),
                List.of(new OutputSpec("Y", DataType.FLOAT, new long[]{-1, -1, -1})),
                Map.of("mode", stringAttr("mode", "edge")), 17, DEFAULT_DOMAIN);
        assertParityWithOrt("pad3d_edge", edgeModel, Map.of("X", x), "Y", 1e-5);
    }

    @Test
    void testCumSumWithIntAttributes() throws Exception {
        Nd4j.getRandom().setSeed(48);
        INDArray x = Nd4j.randn(DataType.FLOAT, 1, 10, 4);

        Map<String, Onnx.AttributeProto> attrs = new LinkedHashMap<>();
        attrs.put("exclusive", intAttr("exclusive", 0));
        attrs.put("reverse", intAttr("reverse", 0));

        Onnx.ModelProto model = buildSingleOpModel("CumSum",
                List.of(dynIn("X", DataType.FLOAT, 1, -1, 4), constIn("axis", Nd4j.scalar(1))),
                List.of(new OutputSpec("Y", DataType.FLOAT, new long[]{1, -1, 4})),
                attrs, 17, DEFAULT_DOMAIN);
        assertParityWithOrt("cumsum_int_attrs", model, Map.of("X", x), "Y", 1e-4);
    }

    @Test
    void testLayerNormalizationSmallEpsilon() throws Exception {
        Nd4j.getRandom().setSeed(49);
        INDArray x = Nd4j.randn(DataType.FLOAT, 1, 6, 16).mul(1e-2);
        INDArray scale = Nd4j.ones(DataType.FLOAT, 16);
        INDArray bias = Nd4j.zeros(DataType.FLOAT, 16);

        Map<String, Onnx.AttributeProto> attrs = new LinkedHashMap<>();
        attrs.put("axis", intAttr("axis", -1));
        attrs.put("epsilon", floatAttr("epsilon", 1e-12f));

        Onnx.ModelProto model = buildSingleOpModel("LayerNormalization",
                List.of(dynIn("X", DataType.FLOAT, 1, -1, 16), constIn("scale", scale), constIn("B", bias)),
                List.of(new OutputSpec("Y", DataType.FLOAT, new long[]{1, -1, 16})),
                attrs, 17, DEFAULT_DOMAIN);
        assertParityWithOrt("layernorm_eps1e12", model, Map.of("X", x), "Y", 1e-4);
    }

    @Test
    void testModFmodFloatingPoint() throws Exception {
        INDArray a = Nd4j.createFromArray(new float[]{-3.7f, -1.2f, 0.5f, 2.3f, 5.8f});
        INDArray b = Nd4j.createFromArray(new float[]{1.0f});

        Onnx.ModelProto model = buildSingleOpModel("Mod",
                List.of(dynIn("A", DataType.FLOAT, -1), constIn("B", b)),
                List.of(new OutputSpec("C", DataType.FLOAT, new long[]{-1})),
                Map.of("fmod", intAttr("fmod", 1)), 17, DEFAULT_DOMAIN);
        assertParityWithOrt("mod_fmod1", model, Map.of("A", a), "C", 1e-5);
    }

    @Test
    void testConvInteger1D() throws Exception {
        INDArray x = Nd4j.createFromArray(new byte[]{10, 20, 30, 40, 50, 60, 70, 80})
                .castTo(DataType.UINT8).reshape(1, 2, 4);
        INDArray w = Nd4j.createFromArray(new byte[]{1, -2, 3, -1, 2, -1, 1, 0, -2, 3, 1, -1}).reshape(2, 2, 3);
        INDArray xzp = Nd4j.scalar(DataType.UINT8, 12);
        INDArray wzp = Nd4j.scalar(DataType.INT8, 0);

        Map<String, Onnx.AttributeProto> attrs = new LinkedHashMap<>();
        attrs.put("strides", intsAttr("strides", 1));
        attrs.put("pads", intsAttr("pads", 1, 1));
        attrs.put("dilations", intsAttr("dilations", 1));
        attrs.put("kernel_shape", intsAttr("kernel_shape", 3));
        attrs.put("group", intAttr("group", 1));

        Onnx.ModelProto model = buildSingleOpModel("ConvInteger",
                List.of(dynIn("X", DataType.UINT8, 1, 2, -1), constIn("W", w),
                        constIn("xzp", xzp), constIn("wzp", wzp)),
                List.of(new OutputSpec("Y", DataType.INT32, new long[]{1, 2, -1})),
                attrs, 17, DEFAULT_DOMAIN);
        assertParityWithOrt("convinteger_1d", model, Map.of("X", x), "Y", 1e-4);
    }

    @Test
    void testMatMulNBits4BitBlockwise() throws Exception {
        int m = 3;
        int k = 48;
        int n = 4;
        int blockSize = 32;
        int nBlocks = (k + blockSize - 1) / blockSize;
        int blobSize = blockSize / 2;

        Nd4j.getRandom().setSeed(50);
        INDArray a = Nd4j.randn(DataType.FLOAT, m, k);

        byte[] packed = new byte[n * nBlocks * blobSize];
        float[] scalesData = new float[n * nBlocks];
        float[][] bRef = new float[k][n];
        for (int col = 0; col < n; col++) {
            for (int blk = 0; blk < nBlocks; blk++) {
                float scale = 0.05f * (1 + col + blk);
                scalesData[col * nBlocks + blk] = scale;
                for (int j = 0; j < blobSize; j++) {
                    int lo = (col * 3 + blk * 5 + j * 2) & 0x0F;
                    int hi = (col * 3 + blk * 5 + j * 2 + 1) & 0x0F;
                    packed[(col * nBlocks + blk) * blobSize + j] = (byte) ((hi << 4) | lo);
                    int kEven = blk * blockSize + 2 * j;
                    int kOdd = kEven + 1;
                    if (kEven < k) {
                        bRef[kEven][col] = (lo - 8) * scale;
                    }
                    if (kOdd < k) {
                        bRef[kOdd][col] = (hi - 8) * scale;
                    }
                }
            }
        }
        INDArray bPacked = Nd4j.createFromArray(packed).castTo(DataType.UINT8).reshape(n, nBlocks, blobSize);
        INDArray scales = Nd4j.createFromArray(scalesData).reshape(n * nBlocks);
        INDArray expected = a.mmul(Nd4j.create(bRef).castTo(DataType.FLOAT));

        Onnx.GraphProto.Builder gb = Onnx.GraphProto.newBuilder().setName("test_matmulnbits");
        gb.addInput(makeSymbolicValueInfo("A", DataType.FLOAT, new long[]{-1, k}));
        gb.addInitializer(OnnxTensorUtils.toTensorProto(bPacked, "B"));
        gb.addInitializer(OnnxTensorUtils.toTensorProto(scales, "scales"));
        gb.addOutput(makeSymbolicValueInfo("Y", DataType.FLOAT, new long[]{-1, n}));

        Onnx.NodeProto node = Onnx.NodeProto.newBuilder()
                .setName("mmnb_0")
                .setOpType("MatMulNBits")
                .setDomain("com.microsoft")
                .addInput("A")
                .addInput("B")
                .addInput("scales")
                .addOutput("Y")
                .addAttribute(intAttr("K", k))
                .addAttribute(intAttr("N", n))
                .addAttribute(intAttr("bits", 4))
                .addAttribute(intAttr("block_size", blockSize))
                .build();
        gb.addNode(node);

        Onnx.ModelProto model = Onnx.ModelProto.newBuilder()
                .setIrVersion(9)
                .addOpsetImport(Onnx.OperatorSetIdProto.newBuilder().setDomain("").setVersion(17))
                .addOpsetImport(Onnx.OperatorSetIdProto.newBuilder().setDomain("com.microsoft").setVersion(1))
                .setGraph(gb.build())
                .build();

        Path onnxFile = tempDir.resolve("matmulnbits_4bit.onnx");
        Files.write(onnxFile, model.toByteArray());

        OnnxFrameworkImporter importer = new OnnxFrameworkImporter();
        try (SameDiff sd = importer.runImport(onnxFile.toAbsolutePath().toString(),
                Collections.emptyMap(), false, false)) {
            INDArray actual = sd.outputSingle(Map.of("A", a), "Y");
            assertArrayEquals(expected.shape(), actual.shape());
            double maxDiff = expected.castTo(DataType.DOUBLE).sub(actual.castTo(DataType.DOUBLE))
                    .amaxNumber().doubleValue();
            assertTrue(maxDiff <= 1e-4, "MatMulNBits max diff " + maxDiff);
        }
    }

    @Test
    void testStftKokoroShapeAndParity() throws Exception {
        Nd4j.getRandom().setSeed(51);
        INDArray signal = Nd4j.randn(DataType.FLOAT, 1, 64);
        float[] hann = new float[20];
        for (int i = 0; i < 20; i++) {
            hann[i] = (float) (0.5 * (1.0 - Math.cos(2.0 * Math.PI * i / 20.0)));
        }
        INDArray window = Nd4j.createFromArray(hann);

        Onnx.ModelProto model = buildSingleOpModel("STFT",
                List.of(dynIn("signal", DataType.FLOAT, 1, -1),
                        constIn("frame_step", Nd4j.scalar(5L)),
                        constIn("window", window),
                        constIn("frame_length", Nd4j.scalar(20L))),
                List.of(new OutputSpec("Y", DataType.FLOAT, new long[]{1, -1, 11, 2})),
                Map.of("onesided", intAttr("onesided", 1)), 17, DEFAULT_DOMAIN);
        assertParityWithOrt("stft_kokoro", model, Map.of("signal", signal), "Y", 1e-4);
    }
}
