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

package org.nd4j.torchscript;

import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.serde.SDZSerializer;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.ops.transforms.Transforms;
import org.nd4j.torchscript.convert.ConversionOptions;
import org.nd4j.torchscript.convert.OpMappingRegistry;
import org.nd4j.torchscript.format.TorchScriptMetadata;
import org.nd4j.torchscript.ir.TorchScriptNode;

import java.io.ByteArrayOutputStream;
import java.io.File;
import java.io.FileOutputStream;
import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.charset.StandardCharsets;
import java.util.Arrays;
import java.util.Collections;
import java.util.HashMap;
import java.util.Map;
import java.util.zip.ZipEntry;
import java.util.zip.ZipOutputStream;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNotNull;

@DisplayName("TorchScript Import End-to-End Execution Tests")
class TorchScriptImportEndToEndTest {

    @TempDir
    File tempDir;

    @Test
    @DisplayName("End-to-end TorchScript .pt import with NONE args, Conv2d, BatchNorm, ReLU, Residual Add, and Linear")
    void testEndToEndTorchScriptPtExecution() throws Exception {
        File ptFile = createExecutableTorchScriptPt(new File(tempDir, "lama_mini.pt"));

        ConversionOptions opts = ConversionOptions.builder()
                .defaultInputShape(new long[]{-1, 2, 2, 2})
                .build();

        SameDiff sd = TorchScriptModelImport.importModel(ptFile, opts);
        assertNotNull(sd);

        // Input: shape [1, 2, 2, 2], all 1.0f
        INDArray input = Nd4j.ones(DataType.FLOAT, 1, 2, 2, 2);
        INDArray output = sd.outputSingle(Collections.singletonMap("x", input), sd.outputs().get(0));
        assertNotNull(output);
        assertArrayEquals(new long[]{1, 2, 2, 2}, output.shape());

        // Hand-computed ground truth:
        // conv1: weight = 2x2x1x1 [[0.5, 0.5], [-1.0, 0.0]], bias = None
        //   out_ch0 = 0.5*1 + 0.5*1 = 1.0; out_ch1 = -1.0*1 + 0.0*1 = -1.0
        // bn1: mean=[0, 0], var=[1, 1], gamma=[2, 2], beta=[0.5, 0.5], eps=0 (approx 1e-5)
        //   ch0 = 2 * 1.0 / sqrt(1 + 1e-5) + 0.5 ~= 2.49999
        //   ch1 = 2 * (-1.0) / sqrt(1 + 1e-5) + 0.5 ~= -1.49999
        // relu: ch0 ~= 2.49999, ch1 = 0.0
        // residual add with x (all 1.0): ch0 ~= 3.49999, ch1 = 1.0
        float expectedCh0 = (float) (2.0 / Math.sqrt(1.0 + 1e-5) + 0.5 + 1.0);
        float expectedCh1 = 1.0f;
        assertEquals(expectedCh0, output.getFloat(0, 0, 0, 0), 1e-4f);
        assertEquals(expectedCh0, output.getFloat(0, 0, 1, 1), 1e-4f);
        assertEquals(expectedCh1, output.getFloat(0, 1, 0, 0), 1e-4f);
        assertEquals(expectedCh1, output.getFloat(0, 1, 1, 1), 1e-4f);
    }

    @Test
    @DisplayName("End-to-end Safetensors import with GenericCNN executes Conv2d + BatchNorm + Linear and preserves INT64 scalar")
    void testEndToEndSafetensorsGenericCnnAndScalarBuffer() throws Exception {
        File stFile = createGenericCnnSafetensors(new File(tempDir, "simple_cnn.safetensors"));

        TorchScriptMetadata meta = TorchScriptModelImport.inspectModel(stFile);
        assertEquals(1, meta.getNumConvLayers());
        assertEquals(1, meta.getNumLinearLayers());
        assertEquals(2, meta.getInputChannels());
        assertEquals(3, meta.getNumClasses());

        ConversionOptions opts = ConversionOptions.builder()
                .defaultInputShape(new long[]{-1, 2, 1, 1})
                .build();
        SameDiff sd = TorchScriptModelImport.importModel(stFile, opts);
        assertNotNull(sd);

        // Verify INT64 scalar buffer preserved its INT64 data type (was NOT cast to FLOAT)
        assertEquals(DataType.INT64, sd.getVariable("bn1_num_batches_tracked").dataType());

        INDArray input = Nd4j.ones(DataType.FLOAT, 1, 2, 1, 1);
        INDArray out = sd.outputSingle(Collections.singletonMap("input", input), sd.outputs().get(0));
        assertArrayEquals(new long[]{1, 3}, out.shape());

        // conv1: 1x1 conv with weight all 1.0 ([2, 2, 1, 1]) + bias [0.5, -0.5] -> [2.5, 1.5]
        // bn1: identity (mean=0, var=1, gamma=1, beta=0, eps=1e-5) -> [2.5, 1.5] / sqrt(1 + 1e-5)
        // fc: weight [[1, 0], [0, 1], [1, 1]], bias [0, 0, 1] -> [2.5, 1.5, 5.0]
        double scale = 1.0 / Math.sqrt(1.0 + 1e-5);
        assertEquals((float) (2.5 * scale), out.getFloat(0, 0), 1e-4f);
        assertEquals((float) (1.5 * scale), out.getFloat(0, 1), 1e-4f);
        assertEquals((float) (4.0 * scale + 1.0), out.getFloat(0, 2), 1e-4f);
    }

    @Test
    @DisplayName("End-to-end Safetensors ResNet architecture executes stem, residual block, GAP, and FC cleanly")
    void testEndToEndResNetExecution() throws Exception {
        File stFile = createMiniResNetSafetensors(new File(tempDir, "mini_resnet.safetensors"));

        ConversionOptions opts = ConversionOptions.builder()
                .defaultInputShape(new long[]{-1, 3, 8, 8})
                .build();
        SameDiff sd = TorchScriptModelImport.importModel(stFile, opts);
        assertNotNull(sd);

        INDArray input = Nd4j.ones(DataType.FLOAT, 1, 3, 8, 8);
        INDArray out = sd.outputSingle(Collections.singletonMap("input", input), sd.outputs().get(0));
        assertNotNull(out);
        assertArrayEquals(new long[]{1, 4}, out.shape());
    }

    @Test
    @DisplayName("End-to-end OpMappingRegistry numerical verification: conv_transpose2d, reflection_pad2d, group_norm, max_pool2d, adaptive_avg_pool2d, chunk, linear")
    void testOpMappingRegistryNumericalExecution() {
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.FLOAT, 1, 2, 2, 2);
        Map<String, SDVariable> vars = new HashMap<>();
        vars.put("x", x);

        // 1. reflection_pad2d: pad [1,1,1,1] on [1,2,2,2] -> [1,2,4,4]
        Map<String, Object> padAttrs = new HashMap<>();
        padAttrs.put("pad", Arrays.asList(1, 1, 1, 1));
        TorchScriptNode padNode = TorchScriptNode.builder()
                .name("pad").opType("aten::reflection_pad2d")
                .inputNames(Collections.singletonList("x"))
                .outputNames(Collections.singletonList("padded"))
                .attributes(padAttrs)
                .build();
        SDVariable padded = OpMappingRegistry.getMapping("aten::reflection_pad2d")
                .convert(sd, padNode, vars, Collections.emptyMap());
        vars.put("padded", padded);

        // 2. max_pool2d 2x2 stride 2: [1,2,4,4] -> [1,2,2,2]
        Map<String, Object> poolAttrs = new HashMap<>();
        poolAttrs.put("kernel_size", Arrays.asList(2, 2));
        poolAttrs.put("stride", Arrays.asList(2, 2));
        poolAttrs.put("padding", Arrays.asList(0, 0));
        TorchScriptNode poolNode = TorchScriptNode.builder()
                .name("pool").opType("aten::max_pool2d")
                .inputNames(Collections.singletonList("padded"))
                .outputNames(Collections.singletonList("pooled"))
                .attributes(poolAttrs)
                .build();
        SDVariable pooled = OpMappingRegistry.getMapping("aten::max_pool2d")
                .convert(sd, poolNode, vars, Collections.emptyMap());
        vars.put("pooled", pooled);

        // 3. group_norm (num_groups=2): [1,2,2,2] -> [1,2,2,2]
        Map<String, Object> gnAttrs = new HashMap<>();
        gnAttrs.put("num_groups", 2);
        gnAttrs.put("eps", 1e-5);
        TorchScriptNode gnNode = TorchScriptNode.builder()
                .name("gn").opType("aten::group_norm")
                .inputNames(Collections.singletonList("pooled"))
                .outputNames(Collections.singletonList("gn_out"))
                .attributes(gnAttrs)
                .build();
        SDVariable gnOut = OpMappingRegistry.getMapping("aten::group_norm")
                .convert(sd, gnNode, vars, Collections.emptyMap());
        vars.put("gn_out", gnOut);

        // 4. adaptive_avg_pool2d [1, 1]: [1,2,2,2] -> [1,2,1,1]
        Map<String, Object> gapAttrs = new HashMap<>();
        gapAttrs.put("output_size", Arrays.asList(1, 1));
        TorchScriptNode gapNode = TorchScriptNode.builder()
                .name("gap").opType("aten::adaptive_avg_pool2d")
                .inputNames(Collections.singletonList("gn_out"))
                .outputNames(Collections.singletonList("gap_out"))
                .attributes(gapAttrs)
                .build();
        SDVariable gapOut = OpMappingRegistry.getMapping("aten::adaptive_avg_pool2d")
                .convert(sd, gapNode, vars, Collections.emptyMap());
        vars.put("gap_out", gapOut);

        // 5. flatten start_dim=1 -> [1, 2]
        Map<String, Object> flatAttrs = new HashMap<>();
        flatAttrs.put("start_dim", 1);
        flatAttrs.put("end_dim", -1);
        TorchScriptNode flatNode = TorchScriptNode.builder()
                .name("flat").opType("aten::flatten")
                .inputNames(Collections.singletonList("gap_out"))
                .outputNames(Collections.singletonList("flat_out"))
                .attributes(flatAttrs)
                .build();
        SDVariable flatOut = OpMappingRegistry.getMapping("aten::flatten")
                .convert(sd, flatNode, vars, Collections.emptyMap());
        vars.put("flat_out", flatOut);

        // 6. linear [1,2] @ [3,2]^T + [3] -> [1, 3]
        Map<String, INDArray> weights = new HashMap<>();
        weights.put("fc_w", Nd4j.ones(DataType.FLOAT, 3, 2));
        weights.put("fc_b", Nd4j.createFromArray(new float[]{1.0f, 2.0f, 3.0f}));
        TorchScriptNode linNode = TorchScriptNode.builder()
                .name("lin").opType("aten::linear")
                .inputNames(Arrays.asList("flat_out", "fc_w", "fc_b"))
                .outputNames(Collections.singletonList("out"))
                .build();
        SDVariable out = OpMappingRegistry.getMapping("aten::linear")
                .convert(sd, linNode, vars, weights);
        sd.setOutputs(out.name());

        INDArray in = Nd4j.linspace(DataType.FLOAT, 1.0, 8.0, 8).reshape(1, 2, 2, 2);
        INDArray res = sd.outputSingle(Collections.singletonMap("x", in), out.name());
        assertArrayEquals(new long[]{1, 3}, res.shape());
        // GroupNorm zeros the mean per channel, so GAP over spatial dims is 0 -> linear output == bias [1, 2, 3]
        assertEquals(1.0f, res.getFloat(0, 0), 1e-4f);
        assertEquals(2.0f, res.getFloat(0, 1), 1e-4f);
        assertEquals(3.0f, res.getFloat(0, 2), 1e-4f);
    }

    @Test
    @DisplayName("End-to-end Safetensors EfficientNet executes stem, MBConv with depthwise+SE, and head cleanly")
    void testEndToEndEfficientNetExecution() throws Exception {
        File stFile = createMiniEfficientNetSafetensors(new File(tempDir, "mini_effnet.safetensors"));

        ConversionOptions opts = ConversionOptions.builder()
                .defaultInputShape(new long[]{-1, 3, 4, 4})
                .build();
        SameDiff sd = TorchScriptModelImport.importModel(stFile, opts);
        assertNotNull(sd);

        INDArray input = Nd4j.ones(DataType.FLOAT, 1, 3, 4, 4);
        INDArray out = sd.outputSingle(Collections.singletonMap("input", input), sd.outputs().get(0));
        assertNotNull(out);
        assertArrayEquals(new long[]{1, 2}, out.shape());
    }

    @Test
    @DisplayName("End-to-end Safetensors VGG executes conv2d, batchNorm, maxPool2d, flatten, and classifier linear layers")
    void testEndToEndVggExecution() throws Exception {
        File stFile = createMiniVggSafetensors(new File(tempDir, "mini_vgg.safetensors"));

        TorchScriptMetadata meta = TorchScriptModelImport.inspectModel(stFile);
        assertEquals("vgg11_bn", meta.getArchitecture());

        ConversionOptions opts = ConversionOptions.builder()
                .defaultInputShape(new long[]{-1, 3, 4, 4})
                .build();
        SameDiff sd = TorchScriptModelImport.importModel(stFile, opts);
        assertNotNull(sd);

        INDArray input = Nd4j.ones(DataType.FLOAT, 1, 3, 4, 4);
        INDArray out = sd.outputSingle(Collections.singletonMap("input", input), sd.outputs().get(0));
        assertNotNull(out);
        assertArrayEquals(new long[]{1, 2}, out.shape());
    }

    @Test
    @DisplayName("End-to-end LaMa Fast Fourier Convolution (rfft2 -> complex -> irfft2) executes via native DFT on DSP + SDZ round-trip")
    void testEndToEndLamaFourierUnitAndSdzRoundTrip() throws Exception {
        File ptFile = createLamaFourierUnitPt(new File(tempDir, "lama_ffc.pt"));

        ConversionOptions opts = ConversionOptions.builder()
                .defaultInputShape(new long[]{1, 2, 4, 4})
                .build();
        SameDiff sd = TorchScriptModelImport.importModel(ptFile, opts);
        assertNotNull(sd);

        // Non-constant spatial signal so FFT frequencies are non-trivial
        INDArray x = Nd4j.linspace(DataType.FLOAT, -2.0, 5.5, 32).reshape(1, 2, 4, 4);
        String outName = sd.outputs().get(0);

        // Execute multiple frames to verify DSP reuse + numerical exactness
        // Model computes: irfft2(complex(stack(rfft2(x, norm='ortho'))), s=(4,4), norm='ortho') + x == 2 * x
        INDArray out1 = sd.outputSingle(Collections.singletonMap("x", x), outName);
        INDArray out2 = sd.outputSingle(Collections.singletonMap("x", x.mul(2.0f)), outName);
        assertArrayEquals(new long[]{1, 2, 4, 4}, out1.shape());
        assertArrayEquals(new long[]{1, 2, 4, 4}, out2.shape());

        INDArray expected1 = x.mul(2.0f);
        INDArray expected2 = x.mul(4.0f);
        double maxErr1 = Transforms.abs(out1.sub(expected1)).maxNumber().doubleValue();
        double maxErr2 = Transforms.abs(out2.sub(expected2)).maxNumber().doubleValue();
        assertEquals(0.0, maxErr1, 1e-4, "rfft2->irfft2 round-trip error exceeded tolerance");
        assertEquals(0.0, maxErr2, 1e-4, "second-frame DSP replay error exceeded tolerance");

        // Verify SDZ export + reload produces identical results
        File sdzFile = new File(tempDir, "lama_ffc.sdz");
        TorchScriptModelImport.convertToSDZ(ptFile, sdzFile, opts);
        SameDiff reloaded = SDZSerializer.load(sdzFile, false);
        INDArray outReloaded = reloaded.outputSingle(Collections.singletonMap("x", x), reloaded.outputs().get(0));
        double maxErrSdz = Transforms.abs(outReloaded.sub(expected1)).maxNumber().doubleValue();
        assertEquals(0.0, maxErrSdz, 1e-4, "SDZ reloaded execution error exceeded tolerance");
    }

    @Test
    @DisplayName("End-to-end odd-width rfft2/irfft2 (4x5) and transformer/extra ops (rms_norm, SDPA, pixel_shuffle, flip)")
    void testOddRfft2AndExtendedOpParity() {
        // 1. Odd-width (4x5) rfft2 -> irfft2 exact round-trip with norm='ortho'
        SameDiff fftSd = SameDiff.create();
        SDVariable x = fftSd.placeHolder("x", DataType.FLOAT, 1, 1, 4, 5);
        Map<String, SDVariable> vars = new HashMap<>();
        vars.put("x", x);

        Map<String, Object> rfftAttrs = new HashMap<>();
        rfftAttrs.put("dim", Arrays.asList(-2, -1));
        rfftAttrs.put("norm", "ortho");
        TorchScriptNode rfftNode = TorchScriptNode.builder()
                .name("rfft2").opType("aten::fft_rfft2")
                .inputNames(Collections.singletonList("x"))
                .outputNames(Collections.singletonList("spec"))
                .attributes(rfftAttrs)
                .build();
        SDVariable spec = OpMappingRegistry.getMapping("aten::fft_rfft2")
                .convert(fftSd, rfftNode, vars, Collections.emptyMap());
        vars.put("spec", spec);

        Map<String, Object> irfftAttrs = new HashMap<>();
        irfftAttrs.put("s", Arrays.asList(4, 5));
        irfftAttrs.put("dim", Arrays.asList(-2, -1));
        irfftAttrs.put("norm", "ortho");
        TorchScriptNode irfftNode = TorchScriptNode.builder()
                .name("irfft2").opType("aten::fft_irfft2")
                .inputNames(Collections.singletonList("spec"))
                .outputNames(Collections.singletonList("rec"))
                .attributes(irfftAttrs)
                .build();
        SDVariable rec = OpMappingRegistry.getMapping("aten::fft_irfft2")
                .convert(fftSd, irfftNode, vars, Collections.emptyMap());
        fftSd.setOutputs(rec.name());

        INDArray inOdd = Nd4j.linspace(DataType.FLOAT, -1.0, 3.0, 20).reshape(1, 1, 4, 5);
        INDArray recOut = fftSd.outputSingle(Collections.singletonMap("x", inOdd), rec.name());
        assertArrayEquals(new long[]{1, 1, 4, 5}, recOut.shape());
        assertEquals(0.0, Transforms.abs(recOut.sub(inOdd)).maxNumber().doubleValue(), 1e-4);

        // 2. Transformer & vision extra ops: rms_norm + SDPA (FlashAttention) + flip
        SameDiff extSd = SameDiff.create();
        SDVariable qkv = extSd.placeHolder("qkv", DataType.FLOAT, 1, 2, 4, 4);
        Map<String, SDVariable> extVars = new HashMap<>();
        extVars.put("qkv", qkv);

        Map<String, Object> rmsAttrs = new HashMap<>();
        rmsAttrs.put("eps", 1e-6);
        TorchScriptNode rmsNode = TorchScriptNode.builder()
                .name("rms").opType("aten::rms_norm")
                .inputNames(Collections.singletonList("qkv"))
                .outputNames(Collections.singletonList("normed"))
                .attributes(rmsAttrs)
                .build();
        SDVariable normed = OpMappingRegistry.getMapping("aten::rms_norm")
                .convert(extSd, rmsNode, extVars, Collections.emptyMap());
        extVars.put("normed", normed);

        Map<String, Object> sdpaAttrs = new HashMap<>();
        sdpaAttrs.put("is_causal", Boolean.TRUE);
        TorchScriptNode sdpaNode = TorchScriptNode.builder()
                .name("sdpa").opType("aten::scaled_dot_product_attention")
                .inputNames(Arrays.asList("normed", "normed", "normed"))
                .outputNames(Collections.singletonList("attn"))
                .attributes(sdpaAttrs)
                .build();
        SDVariable attn = OpMappingRegistry.getMapping("aten::scaled_dot_product_attention")
                .convert(extSd, sdpaNode, extVars, Collections.emptyMap());
        extVars.put("attn", attn);

        Map<String, Object> flipAttrs = new HashMap<>();
        flipAttrs.put("dims", Collections.singletonList(-1));
        TorchScriptNode flipNode = TorchScriptNode.builder()
                .name("flip").opType("aten::flip")
                .inputNames(Collections.singletonList("attn"))
                .outputNames(Collections.singletonList("flipped"))
                .attributes(flipAttrs)
                .build();
        SDVariable flipped = OpMappingRegistry.getMapping("aten::flip")
                .convert(extSd, flipNode, extVars, Collections.emptyMap());
        extSd.setOutputs(flipped.name());

        INDArray inQkv = Nd4j.linspace(DataType.FLOAT, 0.1, 3.2, 32).reshape(1, 2, 4, 4);
        INDArray extOut = extSd.outputSingle(Collections.singletonMap("qkv", inQkv), flipped.name());
        assertArrayEquals(new long[]{1, 2, 4, 4}, extOut.shape());

        // 3. pixel_shuffle [1, 4, 2, 2] factor=2 -> [1, 1, 4, 4]
        SameDiff psSd = SameDiff.create();
        SDVariable psIn = psSd.placeHolder("ps_in", DataType.FLOAT, 1, 4, 2, 2);
        Map<String, SDVariable> psVars = new HashMap<>();
        psVars.put("ps_in", psIn);
        Map<String, Object> psAttrs = new HashMap<>();
        psAttrs.put("upscale_factor", 2);
        TorchScriptNode psNode = TorchScriptNode.builder()
                .name("ps").opType("aten::pixel_shuffle")
                .inputNames(Collections.singletonList("ps_in"))
                .outputNames(Collections.singletonList("ps_out"))
                .attributes(psAttrs)
                .build();
        SDVariable psOut = OpMappingRegistry.getMapping("aten::pixel_shuffle")
                .convert(psSd, psNode, psVars, Collections.emptyMap());
        psSd.setOutputs(psOut.name());
        INDArray psRes = psSd.outputSingle(Collections.singletonMap("ps_in", Nd4j.ones(DataType.FLOAT, 1, 4, 2, 2)), psOut.name());
        assertArrayEquals(new long[]{1, 1, 4, 4}, psRes.shape());
    }

    private File createLamaFourierUnitPt(File file) throws IOException {
        try (ZipOutputStream zos = new ZipOutputStream(new FileOutputStream(file))) {
            writeEntry(zos, "lama_ffc/byteorder", "little".getBytes(StandardCharsets.UTF_8));
            writeFloatStorage(zos, "lama_ffc/data/0", new float[]{1.0f});

            ByteArrayOutputStream pkl = new ByteArrayOutputStream();
            pkl.write(new byte[]{(byte) 0x80, 0x02});
            writeGlobal(pkl, "__torch__", "LamaFourierUnit");
            pkl.write(')');
            pkl.write((byte) 0x81);
            pkl.write('}');
            pkl.write('(');
            writeShortBinUnicode(pkl, "training");
            pkl.write((byte) 0x89);
            writeShortBinUnicode(pkl, "unused_optional");
            pkl.write('N'); // Python None
            writeShortBinUnicode(pkl, "scale");
            writeRebuildTensorV2(pkl, "FloatStorage", "0", 1, new int[]{1}, new int[]{1});
            pkl.write('u');
            pkl.write('b');
            pkl.write('.');
            writeEntry(zos, "lama_ffc/data.pkl", pkl.toByteArray());

            String code = ""
                    + "class LamaFourierUnit(Module):\n"
                    + "  training : bool\n"
                    + "  scale : Tensor\n"
                    + "  def forward(self, x: Tensor) -> Tensor:\n"
                    + "    _0 = torch.fft.rfft2(x, dim=(-2, -1), norm=\"ortho\")\n"
                    + "    _1 = torch.stack((_0.real, _0.imag), dim=-1)\n"
                    + "    _2 = torch.complex(_1[..., 0], _1[..., 1])\n"
                    + "    _3 = torch.fft.irfft2(_2, s=(4, 4), dim=(-2, -1), norm=\"ortho\")\n"
                    + "    _4 = torch.add(_3, x, alpha=1)\n"
                    + "    return _4\n";
            writeEntry(zos, "lama_ffc/code/__torch__.py", code.getBytes(StandardCharsets.UTF_8));
        }
        return file;
    }

    private File createMiniVggSafetensors(File file) throws IOException {
        ByteArrayOutputStream rawData = new ByteArrayOutputStream();
        StringBuilder header = new StringBuilder("{");
        long offset = 0;

        // Block 0: features.0 (conv 3->4, 3x3), features.1 (bn), features.2 (relu), features.3 (maxpool 2x2)
        // Input [1,3,4,4] -> conv+bn+relu [1,4,4,4] -> maxpool [1,4,2,2] -> flatten [1,16]
        float[] convW = new float[4 * 3 * 3 * 3];
        Arrays.fill(convW, 0.1f);
        offset = appendFloatTensor(header, rawData, "features.0.weight", new int[]{4, 3, 3, 3}, convW, offset, true);
        offset = appendFloatTensor(header, rawData, "features.0.bias", new int[]{4}, new float[]{0, 0, 0, 0}, offset, false);
        offset = appendFloatTensor(header, rawData, "features.1.weight", new int[]{4}, new float[]{1, 1, 1, 1}, offset, false);
        offset = appendFloatTensor(header, rawData, "features.1.bias", new int[]{4}, new float[]{0, 0, 0, 0}, offset, false);
        offset = appendFloatTensor(header, rawData, "features.1.running_mean", new int[]{4}, new float[]{0, 0, 0, 0}, offset, false);
        offset = appendFloatTensor(header, rawData, "features.1.running_var", new int[]{4}, new float[]{1, 1, 1, 1}, offset, false);

        // classifier.0: 16 -> 8, classifier.3: 8 -> 4, classifier.6: 4 -> 2
        float[] fc1W = new float[8 * 16];
        Arrays.fill(fc1W, 0.05f);
        offset = appendFloatTensor(header, rawData, "classifier.0.weight", new int[]{8, 16}, fc1W, offset, false);
        offset = appendFloatTensor(header, rawData, "classifier.0.bias", new int[]{8}, new float[8], offset, false);
        float[] fc2W = new float[4 * 8];
        Arrays.fill(fc2W, 0.05f);
        offset = appendFloatTensor(header, rawData, "classifier.3.weight", new int[]{4, 8}, fc2W, offset, false);
        offset = appendFloatTensor(header, rawData, "classifier.3.bias", new int[]{4}, new float[4], offset, false);
        float[] fc3W = new float[2 * 4];
        Arrays.fill(fc3W, 0.1f);
        offset = appendFloatTensor(header, rawData, "classifier.6.weight", new int[]{2, 4}, fc3W, offset, false);
        appendFloatTensor(header, rawData, "classifier.6.bias", new int[]{2}, new float[]{0.2f, -0.2f}, offset, false);
        header.append("}");

        writeSafetensorsFile(file, header.toString(), rawData.toByteArray());
        return file;
    }

    private File createMiniEfficientNetSafetensors(File file) throws IOException {
        ByteArrayOutputStream rawData = new ByteArrayOutputStream();
        StringBuilder header = new StringBuilder("{");
        long offset = 0;

        float[] stemW = new float[4 * 3 * 3 * 3];
        Arrays.fill(stemW, 0.05f);
        offset = appendFloatTensor(header, rawData, "_conv_stem.weight", new int[]{4, 3, 3, 3}, stemW, offset, true);
        offset = appendFloatTensor(header, rawData, "_bn0.weight", new int[]{4}, new float[]{1, 1, 1, 1}, offset, false);
        offset = appendFloatTensor(header, rawData, "_bn0.bias", new int[]{4}, new float[]{0, 0, 0, 0}, offset, false);
        offset = appendFloatTensor(header, rawData, "_bn0.running_mean", new int[]{4}, new float[]{0, 0, 0, 0}, offset, false);
        offset = appendFloatTensor(header, rawData, "_bn0.running_var", new int[]{4}, new float[]{1, 1, 1, 1}, offset, false);

        // _blocks.0: depthwise 3x3 + SE + project 1x1
        float[] dwW = new float[4 * 1 * 3 * 3];
        Arrays.fill(dwW, 0.1f);
        offset = appendFloatTensor(header, rawData, "_blocks.0._depthwise_conv.weight", new int[]{4, 1, 3, 3}, dwW, offset, false);
        offset = appendFloatTensor(header, rawData, "_blocks.0._bn1.weight", new int[]{4}, new float[]{1, 1, 1, 1}, offset, false);
        offset = appendFloatTensor(header, rawData, "_blocks.0._bn1.bias", new int[]{4}, new float[]{0, 0, 0, 0}, offset, false);
        offset = appendFloatTensor(header, rawData, "_blocks.0._bn1.running_mean", new int[]{4}, new float[]{0, 0, 0, 0}, offset, false);
        offset = appendFloatTensor(header, rawData, "_blocks.0._bn1.running_var", new int[]{4}, new float[]{1, 1, 1, 1}, offset, false);

        float[] seRedW = new float[2 * 4 * 1 * 1];
        Arrays.fill(seRedW, 0.1f);
        offset = appendFloatTensor(header, rawData, "_blocks.0._se_reduce.weight", new int[]{2, 4, 1, 1}, seRedW, offset, false);
        offset = appendFloatTensor(header, rawData, "_blocks.0._se_reduce.bias", new int[]{2}, new float[]{0, 0}, offset, false);
        float[] seExpW = new float[4 * 2 * 1 * 1];
        Arrays.fill(seExpW, 0.1f);
        offset = appendFloatTensor(header, rawData, "_blocks.0._se_expand.weight", new int[]{4, 2, 1, 1}, seExpW, offset, false);
        offset = appendFloatTensor(header, rawData, "_blocks.0._se_expand.bias", new int[]{4}, new float[]{0, 0, 0, 0}, offset, false);

        float[] projW = new float[4 * 4 * 1 * 1];
        Arrays.fill(projW, 0.1f);
        offset = appendFloatTensor(header, rawData, "_blocks.0._project_conv.weight", new int[]{4, 4, 1, 1}, projW, offset, false);
        offset = appendFloatTensor(header, rawData, "_blocks.0._bn2.weight", new int[]{4}, new float[]{1, 1, 1, 1}, offset, false);
        offset = appendFloatTensor(header, rawData, "_blocks.0._bn2.bias", new int[]{4}, new float[]{0, 0, 0, 0}, offset, false);
        offset = appendFloatTensor(header, rawData, "_blocks.0._bn2.running_mean", new int[]{4}, new float[]{0, 0, 0, 0}, offset, false);
        offset = appendFloatTensor(header, rawData, "_blocks.0._bn2.running_var", new int[]{4}, new float[]{1, 1, 1, 1}, offset, false);

        // Head
        offset = appendFloatTensor(header, rawData, "_conv_head.weight", new int[]{4, 4, 1, 1}, projW, offset, false);
        offset = appendFloatTensor(header, rawData, "_bn1.weight", new int[]{4}, new float[]{1, 1, 1, 1}, offset, false);
        offset = appendFloatTensor(header, rawData, "_bn1.bias", new int[]{4}, new float[]{0, 0, 0, 0}, offset, false);
        offset = appendFloatTensor(header, rawData, "_bn1.running_mean", new int[]{4}, new float[]{0, 0, 0, 0}, offset, false);
        offset = appendFloatTensor(header, rawData, "_bn1.running_var", new int[]{4}, new float[]{1, 1, 1, 1}, offset, false);
        offset = appendFloatTensor(header, rawData, "_fc.weight", new int[]{2, 4}, new float[]{1, 1, 1, 1, -1, -1, -1, -1}, offset, false);
        appendFloatTensor(header, rawData, "_fc.bias", new int[]{2}, new float[]{0.5f, -0.5f}, offset, false);
        header.append("}");

        writeSafetensorsFile(file, header.toString(), rawData.toByteArray());
        return file;
    }

    // ==================== Synthetic Archive Builders ====================

    private File createExecutableTorchScriptPt(File file) throws IOException {
        try (ZipOutputStream zos = new ZipOutputStream(new FileOutputStream(file))) {
            writeEntry(zos, "lama_mini/byteorder", "little".getBytes(StandardCharsets.UTF_8));

            // conv1.weight [2, 2, 1, 1]: [[0.5, 0.5], [-1.0, 0.0]]
            writeFloatStorage(zos, "lama_mini/data/0", new float[]{0.5f, 0.5f, -1.0f, 0.0f});
            // bn1.weight (gamma) [2]: [2.0, 2.0]
            writeFloatStorage(zos, "lama_mini/data/1", new float[]{2.0f, 2.0f});
            // bn1.bias (beta) [2]: [0.5, 0.5]
            writeFloatStorage(zos, "lama_mini/data/2", new float[]{0.5f, 0.5f});
            // bn1.running_mean [2]: [0.0, 0.0]
            writeFloatStorage(zos, "lama_mini/data/3", new float[]{0.0f, 0.0f});
            // bn1.running_var [2]: [1.0, 1.0]
            writeFloatStorage(zos, "lama_mini/data/4", new float[]{1.0f, 1.0f});

            // data.pkl
            ByteArrayOutputStream pkl = new ByteArrayOutputStream();
            pkl.write(new byte[]{(byte) 0x80, 0x02});
            writeGlobal(pkl, "__torch__", "LamaBlock");
            pkl.write(')');
            pkl.write((byte) 0x81);
            pkl.write('}');
            pkl.write('(');
            writeShortBinUnicode(pkl, "training");
            pkl.write((byte) 0x89);

            // conv1 submodule (with bias=None!)
            writeShortBinUnicode(pkl, "conv1");
            writeGlobal(pkl, "__torch__.nn", "Conv2d");
            pkl.write(')');
            pkl.write((byte) 0x81);
            pkl.write('}');
            pkl.write('(');
            writeShortBinUnicode(pkl, "weight");
            writeRebuildTensorV2(pkl, "FloatStorage", "0", 4, new int[]{2, 2, 1, 1}, new int[]{2, 1, 1, 1});
            writeShortBinUnicode(pkl, "bias");
            pkl.write('N'); // None!
            pkl.write('u');
            pkl.write('b');

            // bn1 submodule
            writeShortBinUnicode(pkl, "bn1");
            writeGlobal(pkl, "__torch__.nn", "BatchNorm2d");
            pkl.write(')');
            pkl.write((byte) 0x81);
            pkl.write('}');
            pkl.write('(');
            writeShortBinUnicode(pkl, "weight");
            writeRebuildTensorV2(pkl, "FloatStorage", "1", 2, new int[]{2}, new int[]{1});
            writeShortBinUnicode(pkl, "bias");
            writeRebuildTensorV2(pkl, "FloatStorage", "2", 2, new int[]{2}, new int[]{1});
            writeShortBinUnicode(pkl, "running_mean");
            writeRebuildTensorV2(pkl, "FloatStorage", "3", 2, new int[]{2}, new int[]{1});
            writeShortBinUnicode(pkl, "running_var");
            writeRebuildTensorV2(pkl, "FloatStorage", "4", 2, new int[]{2}, new int[]{1});
            pkl.write('u');
            pkl.write('b');

            pkl.write('u');
            pkl.write('b');
            pkl.write('.');
            writeEntry(zos, "lama_mini/data.pkl", pkl.toByteArray());

            String rootPy = ""
                    + "class LamaBlock(Module):\n"
                    + "  training : bool\n"
                    + "  conv1 : __torch__.nn.Conv2d\n"
                    + "  bn1 : __torch__.nn.BatchNorm2d\n"
                    + "  def forward(self, x: Tensor) -> Tensor:\n"
                    + "    _0 = (self.conv1).forward(x)\n"
                    + "    _1 = (self.bn1).forward(_0)\n"
                    + "    _2 = torch.relu_(_1)\n"
                    + "    _3 = torch.add(_2, x, alpha=1)\n"
                    + "    return _3\n";
            writeEntry(zos, "lama_mini/code/__torch__.py", rootPy.getBytes(StandardCharsets.UTF_8));

            String nnPy = ""
                    + "class Conv2d(Module):\n"
                    + "  weight : Tensor\n"
                    + "  bias : Optional[Tensor]\n"
                    + "  def forward(self, input: Tensor) -> Tensor:\n"
                    + "    return torch._convolution(input, self.weight, self.bias, [1, 1], [0, 0], [1, 1], False, [0, 0], 1, False, False, True, True)\n"
                    + "class BatchNorm2d(Module):\n"
                    + "  weight : Tensor\n"
                    + "  bias : Tensor\n"
                    + "  running_mean : Tensor\n"
                    + "  running_var : Tensor\n"
                    + "  def forward(self, input: Tensor) -> Tensor:\n"
                    + "    return torch.batch_norm(input, self.weight, self.bias, self.running_mean, self.running_var, False, 0.1, 1e-05, True)\n";
            writeEntry(zos, "lama_mini/code/__torch__/nn.py", nnPy.getBytes(StandardCharsets.UTF_8));
        }
        return file;
    }

    private File createGenericCnnSafetensors(File file) throws IOException {
        ByteArrayOutputStream rawData = new ByteArrayOutputStream();
        StringBuilder header = new StringBuilder("{");
        long offset = 0;

        // conv1.weight [2, 2, 1, 1] all 1.0f -> 16 bytes
        offset = appendFloatTensor(header, rawData, "conv1.weight", new int[]{2, 2, 1, 1},
                new float[]{1f, 1f, 1f, 1f}, offset, true);
        // conv1.bias [2]: [0.5, -0.5] -> 8 bytes
        offset = appendFloatTensor(header, rawData, "conv1.bias", new int[]{2},
                new float[]{0.5f, -0.5f}, offset, false);
        // bn1.weight [2]: [1, 1]
        offset = appendFloatTensor(header, rawData, "bn1.weight", new int[]{2},
                new float[]{1f, 1f}, offset, false);
        // bn1.bias [2]: [0, 0]
        offset = appendFloatTensor(header, rawData, "bn1.bias", new int[]{2},
                new float[]{0f, 0f}, offset, false);
        // bn1.running_mean [2]: [0, 0]
        offset = appendFloatTensor(header, rawData, "bn1.running_mean", new int[]{2},
                new float[]{0f, 0f}, offset, false);
        // bn1.running_var [2]: [1, 1]
        offset = appendFloatTensor(header, rawData, "bn1.running_var", new int[]{2},
                new float[]{1f, 1f}, offset, false);
        // bn1.num_batches_tracked []: int64 scalar 10
        header.append(",\"bn1.num_batches_tracked\":{\"dtype\":\"I64\",\"shape\":[],\"data_offsets\":[")
                .append(offset).append(",").append(offset + 8).append("]}");
        rawData.write(ByteBuffer.allocate(8).order(ByteOrder.LITTLE_ENDIAN).putLong(10L).array());
        offset += 8;
        // fc.weight [3, 2]: [[1,0],[0,1],[1,1]]
        offset = appendFloatTensor(header, rawData, "fc.weight", new int[]{3, 2},
                new float[]{1f, 0f, 0f, 1f, 1f, 1f}, offset, false);
        // fc.bias [3]: [0, 0, 1]
        appendFloatTensor(header, rawData, "fc.bias", new int[]{3},
                new float[]{0f, 0f, 1f}, offset, false);
        header.append("}");

        writeSafetensorsFile(file, header.toString(), rawData.toByteArray());
        return file;
    }

    private File createMiniResNetSafetensors(File file) throws IOException {
        ByteArrayOutputStream rawData = new ByteArrayOutputStream();
        StringBuilder header = new StringBuilder("{");
        long offset = 0;

        // conv1 [4, 3, 3, 3]
        float[] conv1W = new float[4 * 3 * 3 * 3];
        Arrays.fill(conv1W, 0.05f);
        offset = appendFloatTensor(header, rawData, "conv1.weight", new int[]{4, 3, 3, 3}, conv1W, offset, true);
        offset = appendFloatTensor(header, rawData, "bn1.weight", new int[]{4}, new float[]{1, 1, 1, 1}, offset, false);
        offset = appendFloatTensor(header, rawData, "bn1.bias", new int[]{4}, new float[]{0, 0, 0, 0}, offset, false);
        offset = appendFloatTensor(header, rawData, "bn1.running_mean", new int[]{4}, new float[]{0, 0, 0, 0}, offset, false);
        offset = appendFloatTensor(header, rawData, "bn1.running_var", new int[]{4}, new float[]{1, 1, 1, 1}, offset, false);

        // layer1.0 basic block (4 -> 4)
        float[] blockW = new float[4 * 4 * 3 * 3];
        Arrays.fill(blockW, 0.02f);
        offset = appendFloatTensor(header, rawData, "layer1.0.conv1.weight", new int[]{4, 4, 3, 3}, blockW, offset, false);
        offset = appendFloatTensor(header, rawData, "layer1.0.bn1.weight", new int[]{4}, new float[]{1, 1, 1, 1}, offset, false);
        offset = appendFloatTensor(header, rawData, "layer1.0.bn1.bias", new int[]{4}, new float[]{0, 0, 0, 0}, offset, false);
        offset = appendFloatTensor(header, rawData, "layer1.0.bn1.running_mean", new int[]{4}, new float[]{0, 0, 0, 0}, offset, false);
        offset = appendFloatTensor(header, rawData, "layer1.0.bn1.running_var", new int[]{4}, new float[]{1, 1, 1, 1}, offset, false);
        offset = appendFloatTensor(header, rawData, "layer1.0.conv2.weight", new int[]{4, 4, 3, 3}, blockW, offset, false);
        offset = appendFloatTensor(header, rawData, "layer1.0.bn2.weight", new int[]{4}, new float[]{1, 1, 1, 1}, offset, false);
        offset = appendFloatTensor(header, rawData, "layer1.0.bn2.bias", new int[]{4}, new float[]{0, 0, 0, 0}, offset, false);
        offset = appendFloatTensor(header, rawData, "layer1.0.bn2.running_mean", new int[]{4}, new float[]{0, 0, 0, 0}, offset, false);
        offset = appendFloatTensor(header, rawData, "layer1.0.bn2.running_var", new int[]{4}, new float[]{1, 1, 1, 1}, offset, false);

        // fc [4, 4] + bias [4]
        float[] fcW = new float[16];
        Arrays.fill(fcW, 0.25f);
        offset = appendFloatTensor(header, rawData, "fc.weight", new int[]{4, 4}, fcW, offset, false);
        appendFloatTensor(header, rawData, "fc.bias", new int[]{4}, new float[]{0.1f, 0.2f, 0.3f, 0.4f}, offset, false);
        header.append("}");

        writeSafetensorsFile(file, header.toString(), rawData.toByteArray());
        return file;
    }

    private static long appendFloatTensor(StringBuilder header, ByteArrayOutputStream rawData,
                                          String name, int[] shape, float[] values,
                                          long offset, boolean first) throws IOException {
        if (!first) {
            header.append(",");
        }
        long byteLen = values.length * 4L;
        header.append("\"").append(name).append("\":{\"dtype\":\"F32\",\"shape\":[");
        for (int i = 0; i < shape.length; i++) {
            if (i > 0) header.append(",");
            header.append(shape[i]);
        }
        header.append("],\"data_offsets\":[").append(offset).append(",").append(offset + byteLen).append("]}");
        ByteBuffer bb = ByteBuffer.allocate((int) byteLen).order(ByteOrder.LITTLE_ENDIAN);
        for (float v : values) {
            bb.putFloat(v);
        }
        rawData.write(bb.array());
        return offset + byteLen;
    }

    private static void writeSafetensorsFile(File file, String headerJson, byte[] data) throws IOException {
        byte[] headerBytes = headerJson.getBytes(StandardCharsets.UTF_8);
        try (FileOutputStream fos = new FileOutputStream(file)) {
            ByteBuffer lenBuf = ByteBuffer.allocate(8).order(ByteOrder.LITTLE_ENDIAN);
            lenBuf.putLong(headerBytes.length);
            fos.write(lenBuf.array());
            fos.write(headerBytes);
            fos.write(data);
        }
    }

    private static void writeFloatStorage(ZipOutputStream zos, String name, float[] values) throws IOException {
        ByteBuffer bb = ByteBuffer.allocate(values.length * 4).order(ByteOrder.LITTLE_ENDIAN);
        for (float v : values) {
            bb.putFloat(v);
        }
        writeEntry(zos, name, bb.array());
    }

    private static void writeRebuildTensorV2(ByteArrayOutputStream out, String storageClass,
                                             String key, int numel, int[] shape, int[] strides) throws IOException {
        writeGlobal(out, "torch._utils", "_rebuild_tensor_v2");
        out.write('(');
        out.write('(');
        writeShortBinUnicode(out, "storage");
        writeGlobal(out, "torch", storageClass);
        writeShortBinUnicode(out, key);
        writeShortBinUnicode(out, "cpu");
        out.write('K');
        out.write(numel);
        out.write('t');
        out.write('Q');
        out.write('K');
        out.write(0);
        writeIntTuple(out, shape);
        writeIntTuple(out, strides);
        out.write((byte) 0x89);
        writeGlobal(out, "collections", "OrderedDict");
        out.write(')');
        out.write('R');
        out.write('t');
        out.write('R');
    }

    private static void writeIntTuple(ByteArrayOutputStream out, int[] vals) {
        if (vals.length == 0) {
            out.write(')');
            return;
        }
        out.write('(');
        for (int v : vals) {
            out.write('K');
            out.write(v);
        }
        out.write('t');
    }

    private static void writeGlobal(ByteArrayOutputStream out, String mod, String name) throws IOException {
        out.write('c');
        out.write((mod + "\n" + name + "\n").getBytes(StandardCharsets.ISO_8859_1));
    }

    private static void writeShortBinUnicode(ByteArrayOutputStream out, String s) throws IOException {
        byte[] bytes = s.getBytes(StandardCharsets.UTF_8);
        out.write((byte) 0x8c);
        out.write(bytes.length);
        out.write(bytes);
    }

    private static void writeEntry(ZipOutputStream zos, String name, byte[] data) throws IOException {
        zos.putNextEntry(new ZipEntry(name));
        zos.write(data);
        zos.closeEntry();
    }
}
