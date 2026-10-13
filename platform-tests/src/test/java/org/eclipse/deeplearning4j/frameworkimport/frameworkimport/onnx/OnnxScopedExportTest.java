/* SPDX-License-Identifier: Apache-2.0 */
package org.eclipse.deeplearning4j.frameworkimport.frameworkimport.onnx;

import onnx.Onnx;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;
import org.junit.jupiter.params.provider.ValueSource;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.internal.SameDiffOp;
import org.nd4j.common.tests.tags.TagNames;
import org.nd4j.enums.WeightsFormat;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.api.ops.impl.transforms.custom.XwPlusB;
import org.nd4j.linalg.api.ops.impl.layers.convolution.Pooling2D.Divisor;
import org.nd4j.linalg.api.ops.impl.layers.convolution.config.Conv2DConfig;
import org.nd4j.linalg.api.ops.impl.layers.convolution.config.Conv3DConfig;
import org.nd4j.linalg.api.ops.impl.layers.convolution.config.LocalResponseNormalizationConfig;
import org.nd4j.linalg.api.ops.impl.layers.convolution.config.PaddingMode;
import org.nd4j.linalg.api.ops.impl.layers.convolution.config.Pooling2DConfig;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.onnxruntime.runner.OnnxRuntimeRunner;
import org.nd4j.samediff.frameworkimport.onnx.export.OnnxExportConfig;
import org.nd4j.samediff.frameworkimport.onnx.export.OnnxExporter;
import org.nd4j.samediff.frameworkimport.onnx.export.PostExportHookRegistry;
import org.nd4j.samediff.frameworkimport.onnx.importer.OnnxFrameworkImporter;

import java.io.File;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.HashSet;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.stream.Collectors;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.*;

/** Real exports through SameDiff's SPI, executed against the original graph and ONNX Runtime. */
@Tag(TagNames.ONNX)
class OnnxScopedExportTest {
    @TempDir Path tempDir;

    static Stream<Arguments> linearCases() {
        List<Arguments> cases = new ArrayList<>();
        for (boolean transA : new boolean[]{false, true}) {
            for (boolean transB : new boolean[]{false, true}) {
                for (boolean rowBias : new boolean[]{false, true}) {
                    for (DataType dtype : new DataType[]{DataType.FLOAT, DataType.DOUBLE}) {
                        cases.add(Arguments.of(transA, transB, rowBias, dtype));
                    }
                }
            }
        }
        return cases.stream();
    }

    @ParameterizedTest(name = "linear transA={0}, transB={1}, rowBias={2}, dtype={3}")
    @MethodSource("linearCases")
    void linearGemmPreservesInputsAndBias(boolean transA, boolean transB, boolean rowBias, DataType dtype) throws Exception {
        SameDiff sd = SameDiff.create();
        INDArray x = pattern(2, 3).castTo(dtype);
        INDArray w = pattern(3, 4).castTo(dtype);
        if (transA) x = x.transpose().dup('c');
        if (transB) w = w.transpose().dup('c');
        INDArray bias = Nd4j.createFromArray(0.2f, -0.4f, 0.7f, -0.1f).castTo(dtype);
        if (rowBias) bias = bias.reshape(1, 4);
        sd.nn().linear("Y", sd.placeHolder("X", dtype, x.shape()), sd.placeHolder("W", dtype, w.shape()),
                sd.placeHolder("B", dtype, bias.shape()), transA, transB, false);
        assertNotNull(PostExportHookRegistry.INSTANCE.findHook("xw_plus_b"));
        assertTrue(OnnxExporter.canExport(sd));
        assertTrue(OnnxExporter.validateForExport(sd).isEmpty());
        Onnx.ModelProto model = assertExport(sd, Map.of("X", x, "W", w, "B", bias), OnnxExportConfig.DEFAULT);
        Onnx.NodeProto gemm = node(model, "Gemm");
        assertEquals(Arrays.asList("X", "W", "B"), gemm.getInputList());
        assertEquals(Collections.singletonList("Y"), gemm.getOutputList());
        assertEquals(transA ? 1L : 0L, attribute(gemm, "transA").getI());
        assertEquals(transB ? 1L : 0L, attribute(gemm, "transB").getI());
        assertEquals(1.0f, attribute(gemm, "alpha").getF());
        assertEquals(1.0f, attribute(gemm, "beta").getF());
        assertEquals(1, model.getGraph().getNodeCount());
        assertEquals(0, model.getGraph().getInitializerCount(), "runtime W/B must not be frozen");
    }

    @ParameterizedTest(name = "linear transC, transA={0}, transB={1}, rowBias={2}, dtype={3}")
    @MethodSource("linearCases")
    void linearOutputTransposeFollowsBias(boolean transA, boolean transB, boolean rowBias, DataType dtype) throws Exception {
        SameDiff sd = SameDiff.create();
        INDArray x = pattern(2, 3).castTo(dtype);
        INDArray w = pattern(3, 2).castTo(dtype);
        if (transA) x = x.transpose().dup('c');
        if (transB) w = w.transpose().dup('c');
        INDArray bias = Nd4j.createFromArray(0.3f, -0.6f).castTo(dtype);
        if (rowBias) bias = bias.reshape(1, 2);
        sd.nn().linear("Y", sd.placeHolder("X", dtype, x.shape()), sd.placeHolder("W", dtype, w.shape()),
                sd.constant("B", bias), transA, transB, true);
        // Native shape inference currently ignores transC for rectangular results; this square case still
        // checks orientation and the nonuniform bias against the original native op. See the rectangular test below.
        Onnx.ModelProto model = assertExport(sd, Map.of("X", x, "W", w), OnnxExportConfig.DEFAULT);
        Onnx.NodeProto gemm = node(model, "Gemm");
        Onnx.NodeProto transpose = node(model, "Transpose");
        assertEquals(Collections.singletonList(gemm.getOutput(0)), transpose.getInputList());
        assertEquals(Collections.singletonList("Y"), transpose.getOutputList());
        assertEquals(Arrays.asList(1L, 0L), attribute(transpose, "perm").getIntsList());
        assertEquals(2, model.getGraph().getNodeCount());
        assertEquals("B", gemm.getInput(2));
    }

    @Test
    void rectangularLinearOutputTransposeHasIndependentReferenceAndCollisionSafeName() throws Exception {
        SameDiff sd = SameDiff.create();
        INDArray x = pattern(2, 3);
        INDArray w = pattern(3, 4);
        INDArray bias = Nd4j.createFromArray(0.2f, -0.4f, 0.7f, -0.1f);
        sd.nn().linear("Y", sd.placeHolder("X", DataType.FLOAT, 2, 3), sd.var("W", w),
                sd.constant("B", bias), false, false, true);
        String operation = sd.getVariables().get("Y").getOutputOfOp();
        sd.constant(operation + "_onnx_gemm", Nd4j.createFromArray(42.0f));
        sd.setOutputs("Y");
        int variables = sd.getVariables().size();
        int operations = sd.getOps().size();
        File file = Files.createTempFile(tempDir, "linear-transpose", ".onnx").toFile();
        sd.exportToOnnx(file);
        Onnx.ModelProto model = Onnx.ModelProto.parseFrom(Files.readAllBytes(file.toPath()));
        assertTopology(model);
        assertEquals(variables, sd.getVariables().size());
        assertEquals(operations, sd.getOps().size());
        assertNotEquals(operation + "_onnx_gemm", node(model, "Gemm").getOutput(0));
        assertEquals("Y", node(model, "Transpose").getOutput(0));
        // Independent mathematical reference for the rectangular exported result. Native rectangular transC
        // parity additionally requires fixing its existing output-shape contract; no exporter normalization is used.
        // The graph under export remains xw_plus_b, never a rewritten mmul model.
        float[][] expected = new float[4][2];
        for (int n = 0; n < 4; n++) {
            for (int m = 0; m < 2; m++) {
                double value = bias.getDouble(n);
                for (int k = 0; k < 3; k++) value += x.getDouble(m, k) * w.getDouble(k, n);
                expected[n][m] = (float) value;
            }
        }
        try (OnnxRuntimeRunner runner = OnnxRuntimeRunner.builder().modelUri(file.getAbsolutePath()).build()) {
            Map<String, INDArray> actual = runner.exec(Map.of("X", x));
            assertEquals(Set.of("Y"), actual.keySet());
            assertClose(Nd4j.createFromArray(expected), actual.get("Y"));
        }
    }

    @ParameterizedTest(name = "linear initializer-only W/B, batch={0}")
    @ValueSource(ints = {1, 3})
    void linearDefaultFlagsDynamicBatchAndBiasCast(int batch) throws Exception {
        SameDiff sd = SameDiff.create();
        SDVariable input = sd.placeHolder("X", DataType.FLOAT, -1, 3);
        SDVariable weights = sd.var("W", pattern(3, 4));
        SDVariable bias = sd.var("B", Nd4j.createFromArray(1, -2, 3, -4).reshape(1, 4));
        // The short Java constructor has zero IArgs; SDNN's overload normally writes three zeros.
        SDVariable y = new XwPlusB(sd, input, weights, bias).outputVariable();
        sd.updateVariableNameAndReference(y, "Y");
        Onnx.ModelProto model = assertExport(sd, Map.of("X", pattern(batch, 3)), OnnxExportConfig.DEFAULT);
        assertEquals(Collections.singletonList("X"), model.getGraph().getInputList().stream()
                .map(Onnx.ValueInfoProto::getName).collect(Collectors.toList()));
        assertEquals(Set.of("W", "B"), model.getGraph().getInitializerList().stream()
                .map(Onnx.TensorProto::getName).collect(Collectors.toSet()));
        assertEquals(Onnx.TensorProto.DataType.INT32.getNumber(), model.getGraph().getInitializerList().stream()
                .filter(i -> i.getName().equals("B")).findFirst().orElseThrow().getDataType());
        Onnx.NodeProto cast = node(model, "Cast");
        assertEquals(Collections.singletonList("B"), cast.getInputList());
        assertEquals(Onnx.TensorProto.DataType.FLOAT.getNumber(), attribute(cast, "to").getI());
        Onnx.NodeProto gemm = node(model, "Gemm");
        assertEquals(cast.getOutput(0), gemm.getInput(2));
        assertEquals(0L, attribute(gemm, "transA").getI());
        assertEquals(0L, attribute(gemm, "transB").getI());
        assertEquals(Collections.singletonList("Y"), gemm.getOutputList());
    }

    @Test
    void linearUsesNativeEqualityForPartialIntegerFlags() throws Exception {
        SameDiff sd = SameDiff.create();
        XwPlusB linear = new XwPlusB(sd, sd.placeHolder("X", DataType.FLOAT, 2, 3),
                sd.placeHolder("W", DataType.FLOAT, 3, 4), sd.constant("B", Nd4j.zeros(DataType.FLOAT, 4)));
        linear.addIArgument(2L); // Native INT_ARG(0) == 1 is false, unlike a generic nonzero boolean conversion.
        sd.updateVariableNameAndReference(linear.outputVariable(), "Y");
        Onnx.NodeProto gemm = node(assertExport(sd, Map.of("X", pattern(2, 3), "W", pattern(3, 4)),
                OnnxExportConfig.DEFAULT), "Gemm");
        assertEquals(0L, attribute(gemm, "transA").getI());
        assertEquals(0L, attribute(gemm, "transB").getI());
    }

    static Stream<Arguments> mixedLinearDtypes() {
        return Stream.of(
                Arguments.of(DataType.FLOAT, DataType.DOUBLE, DataType.FLOAT, DataType.DOUBLE),
                Arguments.of(DataType.DOUBLE, DataType.FLOAT, DataType.INT, DataType.DOUBLE),
                Arguments.of(DataType.INT, DataType.FLOAT, DataType.FLOAT, DataType.FLOAT),
                Arguments.of(DataType.FLOAT, DataType.FLOAT, DataType.DOUBLE, DataType.FLOAT));
    }

    @ParameterizedTest(name = "linear X={0}, W={1}, B={2} -> {3}")
    @MethodSource("mixedLinearDtypes")
    void linearMixedDtypesExportNativePromotion(DataType xType, DataType wType, DataType bType, DataType promoted)
            throws Exception {
        SameDiff sd = SameDiff.create();
        SDVariable y = sd.nn().linear("Y", sd.placeHolder("X", xType, 2, 3),
                sd.placeHolder("W", wType, 3, 4), sd.placeHolder("B", bType, 4));
        // Native xw_plus_b casts X and W to their pairwise result dtype, then the bias to it.
        assertEquals(promoted, y.dataType());
        INDArray x = xType.isFPType() ? pattern(2, 3).castTo(xType)
                : Nd4j.createFromArray(new int[][]{{1, -2, 3}, {-4, 5, -6}}).castTo(xType);
        // assertExport compares dtype and values of native execution with ONNX Runtime.
        Onnx.ModelProto model = assertExport(sd, Map.of("X", x, "W", pattern(3, 4).castTo(wType),
                "B", Nd4j.createFromArray(1, -2, 3, -4).castTo(bType)), OnnxExportConfig.DEFAULT);
        Onnx.NodeProto gemm = node(model, "Gemm");
        long gemmType = (promoted == DataType.DOUBLE ? Onnx.TensorProto.DataType.DOUBLE
                : Onnx.TensorProto.DataType.FLOAT).getNumber();
        Set<String> cast = new HashSet<>();
        for (Onnx.NodeProto n : model.getGraph().getNodeList()) {
            if (!n.getOpType().equals("Cast")) continue;
            assertEquals(gemmType, attribute(n, "to").getI());
            assertTrue(gemm.getInputList().contains(n.getOutput(0)), "cast must feed Gemm: " + n.getName());
            assertTrue(cast.add(n.getInput(0)));
        }
        Set<String> expectedCast = new HashSet<>();
        if (xType != promoted) expectedCast.add("X");
        if (wType != promoted) expectedCast.add("W");
        if (bType != promoted) expectedCast.add("B");
        assertEquals(expectedCast, cast);
    }

    @Test
    void unsupportedLinearContractsAndUnknownOpsRemainFailClosed() {
        for (long[] biasShape : new long[][]{new long[0], {2, 4}, {4, 1}, {1}}) {
            SameDiff sd = SameDiff.create();
            sd.nn().linear("Y", sd.placeHolder("X", DataType.FLOAT, 2, 3),
                    sd.placeHolder("W", DataType.FLOAT, 3, 4), sd.placeHolder("B", DataType.FLOAT, biasShape));
            IllegalArgumentException error = assertThrows(IllegalArgumentException.class, sd::toOnnxBytes);
            assertTrue(error.getMessage().contains("Linear"));
        }
        SameDiff rankThree = SameDiff.create();
        rankThree.nn().linear("Y", rankThree.placeHolder("X", DataType.FLOAT, 2, 1, 3),
                rankThree.placeHolder("W", DataType.FLOAT, 3, 4), rankThree.placeHolder("B", DataType.FLOAT, 4));
        assertThrows(IllegalArgumentException.class, rankThree::toOnnxBytes);
        SameDiff unsupported = SameDiff.create();
        unsupported.math().square("Y", unsupported.placeHolder("X", DataType.FLOAT, 2, 3));
        assertFalse(OnnxExporter.canExport(unsupported));
        IllegalStateException unmapped = assertThrows(IllegalStateException.class, unsupported::toOnnxBytes);
        assertTrue(unmapped.getMessage().contains("no ONNX mapping"));
    }

    static Stream<Arguments> convolutions() {
        List<Arguments> cases = new ArrayList<>();
        for (boolean nhwc : new boolean[]{false, true}) {
            for (WeightsFormat format : WeightsFormat.values()) {
                for (PaddingMode padding : new PaddingMode[]{PaddingMode.VALID, PaddingMode.SAME}) {
                    cases.add(Arguments.of(nhwc, format, padding));
                }
            }
        }
        return cases.stream();
    }

    @ParameterizedTest(name = "conv2d NHWC={0}, W={1}, padding={2}")
    @MethodSource("convolutions")
    void convolutionLayouts(boolean nhwc, WeightsFormat format, PaddingMode padding) throws Exception {
        SameDiff sd = SameDiff.create();
        INDArray x = pattern(1, 2, 5, 6);
        if (nhwc) x = x.permute(0, 2, 3, 1).dup('c');
        INDArray w = pattern(2, 3, 2, 3);  // YXIO, deliberately non-square with multiple channels
        if (format == WeightsFormat.OIYX) w = w.permute(3, 2, 0, 1).dup('c');
        if (format == WeightsFormat.OYXI) w = w.permute(3, 0, 1, 2).dup('c');
        SDVariable input = sd.placeHolder("X", DataType.FLOAT, x.shape());
        SDVariable weights = sd.placeHolder("W", DataType.FLOAT, w.shape());
        SDVariable bias = sd.constant("B", Nd4j.createFromArray(0.1f, -0.2f, 0.3f));
        sd.cnn().conv2d("Y", input, weights, bias, Conv2DConfig.builder()
                .kH(2).kW(3).sH(2).sW(1).pH(1).pW(1).dH(1).dW(1)
                .dataFormat(nhwc ? "NHWC" : "NCHW").weightsFormat(format).paddingMode(padding).build());
        Onnx.ModelProto model = assertExport(sd, Map.of("X", x, "W", w), OnnxExportConfig.DEFAULT);
        Onnx.NodeProto conv = node(model, "Conv");
        assertEquals(Arrays.asList(2L, 3L), attribute(conv, "kernel_shape").getIntsList());
        assertEquals(Arrays.asList(2L, 1L), attribute(conv, "strides").getIntsList());
        assertFalse(model.getGraph().getInputList().stream().anyMatch(i -> i.getName().equals("B")));
        assertTrue(model.getGraph().getInitializerList().stream().anyMatch(i -> i.getName().equals("B")));
        // Weights are runtime inputs, not frozen/transformed initializer copies.
        assertFalse(model.getGraph().getInitializerList().stream().anyMatch(i -> i.getName().equals("W")));
        assertTrue(model.getGraph().getInputList().stream().anyMatch(i -> i.getName().equals("W")));
    }

    @ParameterizedTest(name = "conv3d channels-last={0}")
    @ValueSource(booleans = {false, true})
    void convolution3dLayout(boolean channelsLast) throws Exception {
        SameDiff sd = SameDiff.create();
        INDArray x = pattern(1, 2, 4, 5, 6);
        if (channelsLast) x = x.permute(0, 2, 3, 4, 1).dup('c');
        INDArray w = pattern(2, 3, 2, 2, 3); // DHWIO
        sd.cnn().conv3d("Y", sd.placeHolder("X", DataType.FLOAT, x.shape()),
                sd.placeHolder("W", DataType.FLOAT, w.shape()), Conv3DConfig.builder()
                        .kD(2).kH(3).kW(2).sD(1).sH(2).sW(1)
                        .paddingMode(PaddingMode.SAME).dataFormat(channelsLast ? "NDHWC" : "NCDHW").build());
        Onnx.NodeProto conv = node(assertExport(sd, Map.of("X", x, "W", w), OnnxExportConfig.DEFAULT), "Conv");
        assertEquals(Arrays.asList(2L, 3L, 2L), attribute(conv, "kernel_shape").getIntsList());
        assertEquals(Arrays.asList(1L, 2L, 1L), attribute(conv, "strides").getIntsList());
    }

    @ParameterizedTest(name = "depthwise NHWC={0}")
    @ValueSource(booleans = {false, true})
    void depthwiseGroupsAndMultiplier(boolean nhwc) throws Exception {
        SameDiff sd = SameDiff.create();
        INDArray x = pattern(1, 3, 4, 5);
        if (nhwc) x = x.permute(0, 2, 3, 1).dup('c');
        INDArray w = pattern(2, 3, 3, 2); // [kH,kW,iC,multiplier], group=3, output channels=6
        sd.cnn().depthWiseConv2d("Y", sd.placeHolder("X", DataType.FLOAT, x.shape()),
                sd.placeHolder("W", DataType.FLOAT, w.shape()), Conv2DConfig.builder().kH(2).kW(3)
                        .dataFormat(nhwc ? "NHWC" : "NCHW").paddingMode(PaddingMode.VALID).build());
        Onnx.ModelProto model = assertExport(sd, Map.of("X", x, "W", w), OnnxExportConfig.DEFAULT);
        assertEquals(3L, attribute(node(model, "Conv"), "group").getI());
        assertEquals(1, model.getGraph().getNodeList().stream().filter(n -> n.getOpType().equals("Reshape")).count());
        assertNotNull(PostExportHookRegistry.INSTANCE.findHook("depthwise_conv2d"));
    }

    static Stream<Arguments> pools() {
        List<Arguments> cases = new ArrayList<>();
        for (boolean nhwc : new boolean[]{false, true}) {
            for (PaddingMode padding : new PaddingMode[]{PaddingMode.VALID, PaddingMode.SAME}) {
                cases.add(Arguments.of(false, nhwc, padding, Divisor.EXCLUDE_PADDING));
                for (Divisor divisor : Divisor.values()) cases.add(Arguments.of(true, nhwc, padding, divisor));
            }
        }
        return cases.stream();
    }

    @ParameterizedTest(name = "pool average={0}, NHWC={1}, padding={2}, divisor={3}")
    @MethodSource("pools")
    void poolingAttributes(boolean average, boolean nhwc, PaddingMode padding, Divisor divisor) throws Exception {
        SameDiff sd = SameDiff.create();
        INDArray x = pattern(1, 2, 5, 6);
        if (nhwc) x = x.permute(0, 2, 3, 1).dup('c');
        SDVariable input = sd.placeHolder("X", DataType.FLOAT, x.shape());
        Pooling2DConfig config = Pooling2DConfig.builder().kH(2).kW(3).sH(2).sW(1).pH(1).pW(1)
                .dH(1).dW(1).isNHWC(nhwc).paddingMode(padding).divisor(divisor).build();
        if (average) sd.cnn().avgPooling2d("Y", input, config);
        else sd.cnn().maxPooling2d("Y", input, config);
        Onnx.NodeProto pool = node(assertExport(sd, Map.of("X", x), OnnxExportConfig.DEFAULT),
                average ? "AveragePool" : "MaxPool");
        assertEquals(Arrays.asList(2L, 3L), attribute(pool, "kernel_shape").getIntsList());
        assertEquals(0L, attribute(pool, "ceil_mode").getI());
        if (average) assertEquals(divisor.ordinal(), attribute(pool, "count_include_pad").getI());
        if (padding == PaddingMode.SAME) {
            assertEquals("SAME_UPPER", attribute(pool, "auto_pad").getS().toStringUtf8());
            assertFalse(pool.getAttributeList().stream().anyMatch(a -> a.getName().equals("pads")));
        } else assertEquals(Arrays.asList(1L, 1L, 1L, 1L), attribute(pool, "pads").getIntsList());
    }

    @ParameterizedTest(name = "dilated pool average={0}")
    @ValueSource(booleans = {false, true})
    void poolingNonDefaultDilation(boolean average) throws Exception {
        SameDiff sd = SameDiff.create();
        INDArray x = pattern(1, 2, 7, 6);
        SDVariable input = sd.placeHolder("X", DataType.FLOAT, x.shape());
        Pooling2DConfig pool = Pooling2DConfig.builder().kH(2).kW(3).sH(2).sW(1).pH(1).pW(1)
                .dH(2).dW(1).paddingMode(PaddingMode.VALID).build();
        if (average) sd.cnn().avgPooling2d("Y", input, pool);
        else sd.cnn().maxPooling2d("Y", input, pool);
        // AveragePool gained dilation in opset 19; MaxPool already has it in the default opset.
        OnnxExportConfig config = OnnxExportConfig.builder().opsetVersion(average ? 19 : 13).build();
        Onnx.NodeProto node = node(assertExport(sd, Map.of("X", x), config), average ? "AveragePool" : "MaxPool");
        assertEquals(Arrays.asList(2L, 1L), attribute(node, "dilations").getIntsList());
    }

    static Stream<Arguments> reductions() {
        List<Arguments> cases = new ArrayList<>();
        for (String op : Arrays.asList("sum", "mean", "max", "min", "prod")) {
            for (boolean keep : new boolean[]{false, true}) {
                for (long opset : new long[]{13, 18}) cases.add(Arguments.of(op, keep, opset));
            }
        }
        return cases.stream();
    }

    @ParameterizedTest(name = "reduce {0}, keepdims={1}, opset={2}")
    @MethodSource("reductions")
    void reductionAxesAndKeepdims(String kind, boolean keep, long opset) throws Exception {
        SameDiff sd = SameDiff.create();
        INDArray x = pattern(2, 3, 4);
        SDVariable input = sd.placeHolder("X", DataType.FLOAT, x.shape());
        switch (kind) {
            case "sum": input.sum("Y", keep, -1); break;
            case "mean": input.mean("Y", keep, -1); break;
            case "max": input.max("Y", keep, -1); break;
            case "min": input.min("Y", keep, -1); break;
            case "prod": input.prod("Y", keep, -1); break;
            default: throw new AssertionError(kind);
        }
        Onnx.ModelProto model = assertExport(sd, Map.of("X", x), OnnxExportConfig.builder().opsetVersion(opset).build());
        Onnx.NodeProto reduce = model.getGraph().getNode(0);
        assertEquals(keep ? 1L : 0L, attribute(reduce, "keepdims").getI());
        if (kind.equals("sum") || opset >= 18) {
            assertEquals(2, reduce.getInputCount());
            Onnx.TensorProto axes = model.getGraph().getInitializerList().stream()
                    .filter(t -> t.getName().equals(reduce.getInput(1))).findFirst().orElseThrow();
            assertEquals(Onnx.TensorProto.DataType.INT64.getNumber(), axes.getDataType());
            assertEquals(Collections.singletonList(-1L), axes.getInt64DataList());
            assertFalse(reduce.getAttributeList().stream().anyMatch(a -> a.getName().equals("axes")));
        } else assertEquals(Collections.singletonList(-1L), attribute(reduce, "axes").getIntsList());
    }

    @ParameterizedTest
    @ValueSource(booleans = {false, true})
    void reduceAllDoesNotEmitSentinelAxis(boolean keep) throws Exception {
        SameDiff sd = SameDiff.create();
        INDArray x = pattern(2, 3);
        sd.placeHolder("X", DataType.FLOAT, x.shape()).sum("Y", keep);
        Onnx.NodeProto reduce = node(assertExport(sd, Map.of("X", x), OnnxExportConfig.DEFAULT), "ReduceSum");
        assertEquals(1, reduce.getInputCount());
        assertFalse(reduce.getAttributeList().stream().anyMatch(a -> a.getName().equals("axes")));
    }

    @ParameterizedTest
    @ValueSource(longs = {13, 18})
    void runtimeReductionAxesAreInt64Inputs(long opset) throws Exception {
        SameDiff sd = SameDiff.create();
        INDArray x = pattern(2, 3, 4);
        SDVariable input = sd.placeHolder("X", DataType.FLOAT, x.shape());
        SDVariable axes = sd.placeHolder("axes", DataType.INT, 1);
        sd.math().sum("Y", input, axes, true);
        Onnx.ModelProto model = assertExport(sd, Map.of("X", x, "axes", Nd4j.createFromArray(1)),
                OnnxExportConfig.builder().opsetVersion(opset).build());
        assertEquals(Onnx.TensorProto.DataType.INT64.getNumber(), attribute(node(model, "Cast"), "to").getI());
    }

    @Test
    void emptyRuntimeReductionAxesAreANoop() throws Exception {
        SameDiff sd = SameDiff.create();
        INDArray x = pattern(2, 3);
        SDVariable input = sd.placeHolder("X", DataType.FLOAT, x.shape());
        SDVariable axes = sd.placeHolder("axes", DataType.INT64, 0);
        sd.math().sum("Y", input, axes, false);
        Onnx.ModelProto model = assertExport(sd, Map.of("X", x, "axes", Nd4j.emptyWithShape(new long[]{0}, DataType.INT64)),
                OnnxExportConfig.DEFAULT);
        assertEquals(1L, attribute(node(model, "ReduceSum"), "noop_with_empty_axes").getI());
    }

    @Test
    void explicitEmptyConstantAxesRemainANoopInOpset13() throws Exception {
        SameDiff sd = SameDiff.create();
        INDArray x = pattern(2, 3);
        SDVariable input = sd.placeHolder("X", DataType.FLOAT, x.shape());
        SDVariable axes = sd.constant("axes", Nd4j.emptyWithShape(new long[]{0}, DataType.INT64));
        sd.math().mean("Y", input, axes, false);
        Onnx.ModelProto model = assertExport(sd, Map.of("X", x), OnnxExportConfig.DEFAULT);
        assertEquals(1, model.getGraph().getNodeCount());
        assertEquals("Identity", model.getGraph().getNode(0).getOpType());
    }

    // -- ReductionExportHook's DynamicCustomOp branch (generic/declarable reduce ops),
    // as opposed to the legacy BaseReduceOp branch exercised by
    // emptyRuntimeReductionAxesAreANoop / explicitEmptyConstantAxesRemainANoopInOpset13
    // above (sd.math().sum/mean create BaseReduceOp instances, never DynamicCustomOp).
    // D7 migrated reduce_sum/reduce_max/reduce_min/reduce_prod/reduce_norm1/reduce_norm2
    // to reduce-all-dimensions for an empty axes tensor, matching the ONNX default;
    // only reduce_mean and reduce_logsumexp still intercept an explicit empty axes
    // tensor natively and return the input unchanged.

    /**
     * A raw, generic DynamicCustomOp (not one of the dedicated Java wrapper classes like
     * {@code Sum}/{@code Mean}/{@code LogSumExp}) must override calculateOutputDataTypes
     * itself -- DifferentialFunction's default throws UnsupportedOperationException.
     * Every dedicated reduce op wrapper returns the input dtype unchanged; do the same here.
     */
    private static DynamicCustomOp reduceOp(String opName, SameDiff sd, SDVariable... args) {
        return new DynamicCustomOp(opName, sd, args) {
            @Override
            public List<DataType> calculateOutputDataTypes(List<DataType> dataTypes) {
                return Collections.singletonList(dataTypes.get(0));
            }
        };
    }

    @Test
    void dynamicCustomOpReduceSumEmptyRuntimeAxesReducesAll() throws Exception {
        SameDiff sd = SameDiff.create();
        INDArray x = pattern(2, 3);
        SDVariable input = sd.placeHolder("X", DataType.FLOAT, x.shape());
        SDVariable axes = sd.placeHolder("axes", DataType.INT64, 0);
        DynamicCustomOp op = reduceOp("reduce_sum", sd, input, axes);
        op.addBArgument(false);
        sd.updateVariableNameAndReference(op.outputVariable(), "Y");
        Onnx.ModelProto model = assertExport(sd,
                Map.of("X", x, "axes", Nd4j.emptyWithShape(new long[]{0}, DataType.INT64)),
                OnnxExportConfig.DEFAULT);
        Onnx.NodeProto reduce = node(model, "ReduceSum");
        assertEquals(0L, attribute(reduce, "noop_with_empty_axes").getI());
        assertEquals(2, reduce.getInputCount());
    }

    @Test
    void dynamicCustomOpReduceMaxEmptyRuntimeAxesReducesAll() throws Exception {
        SameDiff sd = SameDiff.create();
        INDArray x = pattern(2, 3);
        SDVariable input = sd.placeHolder("X", DataType.FLOAT, x.shape());
        SDVariable axes = sd.placeHolder("axes", DataType.INT64, 0);
        DynamicCustomOp op = reduceOp("reduce_max", sd, input, axes);
        op.addBArgument(false);
        sd.updateVariableNameAndReference(op.outputVariable(), "Y");
        Onnx.ModelProto model = assertExport(sd,
                Map.of("X", x, "axes", Nd4j.emptyWithShape(new long[]{0}, DataType.INT64)),
                OnnxExportConfig.builder().opsetVersion(18).build());
        Onnx.NodeProto reduce = node(model, "ReduceMax");
        assertEquals(0L, attribute(reduce, "noop_with_empty_axes").getI());
        assertEquals(2, reduce.getInputCount());
    }

    @Test
    void dynamicCustomOpReduceMeanEmptyRuntimeAxesIsANoop() throws Exception {
        SameDiff sd = SameDiff.create();
        INDArray x = pattern(2, 3);
        SDVariable input = sd.placeHolder("X", DataType.FLOAT, x.shape());
        SDVariable axes = sd.placeHolder("axes", DataType.INT64, 0);
        DynamicCustomOp op = reduceOp("reduce_mean", sd, input, axes);
        op.addBArgument(false);
        sd.updateVariableNameAndReference(op.outputVariable(), "Y");
        Onnx.ModelProto model = assertExport(sd,
                Map.of("X", x, "axes", Nd4j.emptyWithShape(new long[]{0}, DataType.INT64)),
                OnnxExportConfig.builder().opsetVersion(18).build());
        Onnx.NodeProto reduce = node(model, "ReduceMean");
        assertEquals(1L, attribute(reduce, "noop_with_empty_axes").getI());
        assertEquals(2, reduce.getInputCount());
    }

    @Test
    void dynamicCustomOpReduceLogSumExpConstantEmptyAxesCollapsesToIdentity() throws Exception {
        // reduce_logsumexp is "compound" (applies Exp/Log around the reduction), so a
        // constant empty axes tensor must export as a plain Identity, not a Reduce node
        // relying on noop_with_empty_axes (which would still apply Exp/Log at runtime).
        SameDiff sd = SameDiff.create();
        INDArray x = pattern(2, 3);
        SDVariable input = sd.placeHolder("X", DataType.FLOAT, x.shape());
        SDVariable axes = sd.constant("axes", Nd4j.emptyWithShape(new long[]{0}, DataType.INT64));
        DynamicCustomOp op = reduceOp("reduce_logsumexp", sd, input, axes);
        op.addTArgument(0.0);
        sd.updateVariableNameAndReference(op.outputVariable(), "Y");
        Onnx.ModelProto model = assertExport(sd, Map.of("X", x), OnnxExportConfig.DEFAULT);
        assertEquals(1, model.getGraph().getNodeCount());
        assertEquals("Identity", model.getGraph().getNode(0).getOpType());
    }

    @Test
    void dynamicCustomOpReduceLogSumExpRuntimeEmptyAxesUsesIfBranch() throws Exception {
        // A runtime (non-constant) empty axes tensor can't be resolved at export time,
        // so the compound reduce_logsumexp path must emit a Size->Equal->If branch
        // instead of relying on the plain noop_with_empty_axes attribute.
        SameDiff sd = SameDiff.create();
        INDArray x = pattern(2, 3);
        SDVariable input = sd.placeHolder("X", DataType.FLOAT, x.shape());
        SDVariable axes = sd.placeHolder("axes", DataType.INT64, 0);
        DynamicCustomOp op = reduceOp("reduce_logsumexp", sd, input, axes);
        op.addTArgument(0.0);
        sd.updateVariableNameAndReference(op.outputVariable(), "Y");
        Onnx.ModelProto model = assertExport(sd,
                Map.of("X", x, "axes", Nd4j.emptyWithShape(new long[]{0}, DataType.INT64)),
                OnnxExportConfig.builder().opsetVersion(18).build());
        Onnx.NodeProto branch = node(model, "If");
        assertEquals(Set.of("then_branch", "else_branch"),
                branch.getAttributeList().stream().map(Onnx.AttributeProto::getName).collect(Collectors.toSet()));
        assertFalse(model.getGraph().getNodeList().stream().anyMatch(n -> n.getOpType().equals("ReduceLogSumExp")));
    }

    @Test
    void castUsesOnnxTypeCode() throws Exception {
        SameDiff sd = SameDiff.create();
        INDArray x = pattern(2, 3);
        SDVariable output = sd.placeHolder("X", DataType.FLOAT, x.shape()).castTo(DataType.INT64);
        sd.updateVariableNameAndReference(output, "Y");
        Onnx.NodeProto cast = node(assertExport(sd, Map.of("X", x), OnnxExportConfig.DEFAULT), "Cast");
        assertEquals(Onnx.TensorProto.DataType.INT64.getNumber(), attribute(cast, "to").getI());
    }

    @Test
    void batchNormBuiltInIsInvokedByExport() throws Exception {
        SameDiff sd = SameDiff.create();
        INDArray x = pattern(1, 2, 3, 4);
        sd.nn().batchNorm("Y", sd.placeHolder("X", DataType.FLOAT, x.shape()),
                sd.constant("mean", Nd4j.createFromArray(0.2f, -0.1f)),
                sd.constant("variance", Nd4j.createFromArray(0.8f, 1.1f)),
                sd.constant("gamma", Nd4j.createFromArray(1.2f, 0.9f)),
                sd.constant("beta", Nd4j.createFromArray(-0.2f, 0.4f)), 0.003, 1);
        Onnx.NodeProto norm = node(assertExport(sd, Map.of("X", x), OnnxExportConfig.DEFAULT), "BatchNormalization");
        assertEquals(Arrays.asList("X", "gamma", "beta", "mean", "variance"), norm.getInputList());
        assertEquals(0.003, attribute(norm, "epsilon").getF(), 1e-8);
        assertNotNull(PostExportHookRegistry.INSTANCE.findHook("batchnorm"));
    }

    @ParameterizedTest(name = "LRN half-window={0}")
    @ValueSource(ints = {1, 2})
    void lrnRequiredSizeLayoutAndAlpha(int depth) throws Exception {
        SameDiff sd = SameDiff.create();
        INDArray x = pattern(2, 2, 3, 5); // native channel axis last
        sd.cnn().localResponseNormalization("Y", sd.placeHolder("X", DataType.FLOAT, x.shape()),
                LocalResponseNormalizationConfig.builder().depth(depth).bias(1.2).alpha(0.04).beta(0.6).build());
        Onnx.NodeProto lrn = node(assertExport(sd, Map.of("X", x), OnnxExportConfig.DEFAULT), "LRN");
        assertEquals(2L * depth + 1, attribute(lrn, "size").getI());
        assertEquals(0.04 * (2 * depth + 1), attribute(lrn, "alpha").getF(), 1e-7);
        assertEquals(1.2, attribute(lrn, "bias").getF(), 1e-7);
        assertEquals(0.6, attribute(lrn, "beta").getF(), 1e-7);
    }

    @Test
    void lrnOptionalDefaultsAgreeWithImportAndRuntime() throws Exception {
        SameDiff sd = SameDiff.create();
        INDArray x = pattern(1, 2, 3, 5);
        sd.cnn().localResponseNormalization("Y", sd.placeHolder("X", DataType.FLOAT, x.shape()),
                LocalResponseNormalizationConfig.builder().depth(1).alpha(1e-4 / 3).bias(1).beta(0.75).build());
        Map<String, INDArray> feeds = Map.of("X", x);
        Onnx.ModelProto exported = assertExport(sd, feeds, OnnxExportConfig.DEFAULT);
        Onnx.GraphProto.Builder graph = exported.getGraph().toBuilder();
        for (int i = 0; i < graph.getNodeCount(); i++) {
            Onnx.NodeProto n = graph.getNode(i);
            if (n.getOpType().equals("LRN")) {
                // Only optional defaults are omitted: size must remain present.
                graph.setNode(i, n.toBuilder().clearAttribute().addAttribute(attribute(n, "size")));
            }
        }
        File file = Files.createTempFile(tempDir, "lrn-defaults", ".onnx").toFile();
        Files.write(file.toPath(), exported.toBuilder().setGraph(graph).build().toByteArray());
        SameDiff imported = new OnnxFrameworkImporter().runImport(file.getAbsolutePath(), feeds, false, false);
        INDArray expected = sd.output(feeds, "Y").get("Y");
        assertClose(expected, imported.output(feeds, "Y").get("Y"));
        try (OnnxRuntimeRunner runner = OnnxRuntimeRunner.builder().modelUri(file.getAbsolutePath()).build()) {
            assertClose(expected, runner.exec(feeds).get("Y"));
        }
    }

    @Test
    void topologyUsesProducersNotConsumerListsOrMapOrder() throws Exception {
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("X", DataType.FLOAT, 2, 3);
        SDVariable a = sd.math().abs("A", x);
        SDVariable b = sd.math().neg("B", a);
        sd.math().add("Y", b, a); // fan-out and reconvergence
        // Deliberately adversarial storage order, not a workaround for execution order.
        List<SameDiffOp> reversed = new ArrayList<>(sd.getOps().values());
        Collections.reverse(reversed);
        Map<String, SameDiffOp> reordered = new LinkedHashMap<>();
        reversed.forEach(op -> reordered.put(op.getName(), op));
        sd.getOps().clear();
        sd.getOps().putAll(reordered);
        assertExport(sd, Map.of("X", pattern(2, 3)), OnnxExportConfig.DEFAULT);
    }

    @Test
    void cyclicGraphIsRejectedInsteadOfEmittingInvalidOrder() {
        SameDiff sd = SameDiff.create();
        SDVariable a = sd.math().abs("A", sd.placeHolder("X", DataType.FLOAT, 2, 3));
        sd.math().neg("Y", a);
        SameDiffOp producer = sd.getOps().get(sd.getVariables().get("A").getOutputOfOp());
        producer.setInputsToOp(Collections.singletonList("Y"));
        IllegalStateException error = assertThrows(IllegalStateException.class, sd::toOnnxBytes);
        assertTrue(error.getMessage().contains("cyclic SameDiff graph"));
    }

    private Onnx.ModelProto assertExport(SameDiff sd, Map<String, INDArray> feeds, OnnxExportConfig config) throws Exception {
        sd.setOutputs("Y");
        int variables = sd.getVariables().size();
        int operations = sd.getOps().size();
        File file = Files.createTempFile(tempDir, "scoped-export", ".onnx").toFile();
        sd.exportToOnnx(file, config); // actual SPI/provider/registry path, never direct hook calls
        Onnx.ModelProto model = Onnx.ModelProto.parseFrom(Files.readAllBytes(file.toPath()));
        assertEquals(variables, sd.getVariables().size(), "export must not add SameDiff variables");
        assertEquals(operations, sd.getOps().size(), "export must not rewrite SameDiff operations");
        assertTopology(model);
        // Export a fresh graph: native execution must not be needed to populate export attributes.
        INDArray expected = sd.output(feeds, "Y").get("Y");
        assertNotNull(expected);
        try (OnnxRuntimeRunner runner = OnnxRuntimeRunner.builder().modelUri(file.getAbsolutePath()).build()) {
            Map<String, INDArray> actual = runner.exec(feeds);
            assertEquals(Set.of("Y"), actual.keySet());
            assertClose(expected, actual.get("Y"));
        }
        return model;
    }

    private static void assertTopology(Onnx.ModelProto model) {
        Set<String> available = new HashSet<>();
        model.getGraph().getInputList().forEach(i -> available.add(i.getName()));
        model.getGraph().getInitializerList().forEach(i -> available.add(i.getName()));
        for (Onnx.NodeProto n : model.getGraph().getNodeList()) {
            for (String input : n.getInputList()) {
                if (!input.isEmpty()) assertTrue(available.contains(input), "producer missing before " + n.getName() + ": " + input);
            }
            for (String output : n.getOutputList()) assertTrue(available.add(output), "duplicate tensor producer: " + output);
        }
        model.getGraph().getOutputList().forEach(o -> assertTrue(available.contains(o.getName())));
    }

    private static Onnx.NodeProto node(Onnx.ModelProto model, String type) {
        List<Onnx.NodeProto> nodes = new ArrayList<>();
        for (Onnx.NodeProto n : model.getGraph().getNodeList()) if (n.getOpType().equals(type)) nodes.add(n);
        assertEquals(1, nodes.size(), "expected exactly one " + type);
        return nodes.get(0);
    }

    private static Onnx.AttributeProto attribute(Onnx.NodeProto node, String name) {
        return node.getAttributeList().stream().filter(a -> a.getName().equals(name)).findFirst()
                .orElseThrow(() -> new AssertionError("missing " + name + " on " + node.getName()));
    }

    private static INDArray pattern(long... shape) {
        int count = Math.toIntExact(Arrays.stream(shape).reduce(1, Math::multiplyExact));
        float[] values = new float[count];
        for (int i = 0; i < count; i++) values[i] = (i % 13 - 6) * 0.17f + 0.03f;
        return Nd4j.createFromArray(values).reshape(shape);
    }

    private static void assertClose(INDArray expected, INDArray actual) {
        assertNotNull(actual, "missing Y");
        assertEquals(expected.dataType(), actual.dataType(), "dtype must not be silently cast for comparison");
        assertArrayEquals(expected.shape(), actual.shape());
        if (!expected.dataType().isFPType()) {
            assertEquals(expected, actual);
            return;
        }
        double[] e = expected.dup('c').data().asDouble();
        double[] a = actual.dup('c').data().asDouble();
        assertEquals(e.length, a.length);
        for (int i = 0; i < e.length; i++) {
            assertTrue(Double.isFinite(e[i]), "non-finite SameDiff value at " + i);
            assertTrue(Double.isFinite(a[i]), "non-finite ONNX Runtime value at " + i);
            assertEquals(e[i], a[i], 1e-5 + 1e-5 * Math.abs(e[i]), "Y at " + i);
        }
    }
}
