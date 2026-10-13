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
import org.junit.jupiter.api.io.TempDir;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;
import org.junit.jupiter.api.Test;
import org.nd4j.autodiff.functions.DifferentialFunction;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.internal.SameDiffOp;
import org.nd4j.common.tests.tags.TagNames;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.impl.layers.convolution.LocalResponseNormalization;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.onnxruntime.runner.OnnxRuntimeRunner;
import org.nd4j.samediff.frameworkimport.onnx.importer.OnnxFrameworkImporter;

import java.io.File;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.List;
import java.util.Map;

import static org.eclipse.deeplearning4j.frameworkimport.frameworkimport.onnx.OnnxOpTestHelper.*;
import static org.junit.jupiter.api.Assertions.*;

/**
 * ONNX LRN import against the ONNX operator spec.
 * <p>
 * ONNX normalises over channel axis 1 of an (N, C, D1..Dk) input:
 * square_sum[c] = sum of X[c']^2 for c' in [c - floor((size - 1) / 2), c + ceil((size - 1) / 2)] (clipped to [0, C)),
 * Y = X / (bias + alpha / size * square_sum)^beta.
 * Native lrn normalises the LAST axis with half windows and alpha as given, so the import permutes, maps the window to
 * depthBefore = floor((size - 1) / 2), depthAfter = ceil((size - 1) / 2) and divides alpha by size. An even size is an
 * asymmetric window (one more channel after the centre than before), which is exactly what a symmetric-only mapping
 * gets wrong.
 * <p>
 * Expectations come from {@link #referenceLrn}, a plain double-precision loop over the spec equation. ONNX Runtime
 * runs the same model as an independent check of that reference wherever its CPU LRN kernel takes the case: 4-D input
 * and an odd size only (onnxruntime lrn.h enforces {@code size_ % 2 == 1}, although the ONNX spec defines even sizes).
 * Even sizes are checked against the spec reference alone, which {@link #testEvenSizeWindowIsAfterTheCentre} pins to
 * hand-computed values.
 * alpha, beta and bias are all non-default so a missing alpha / size, a dropped bias or a wrong beta changes Y.
 */
@Tag(TagNames.ONNX)
public class OnnxLrnImportTest {

    private static final float ALPHA = 0.3f;
    private static final float BETA = 0.6f;
    private static final float BIAS = 1.7f;
    private static final double TOLERANCE = 2e-5;

    @TempDir
    Path tempDir;

    /** NCHW [2, 5, 3, 3]: odd sizes (symmetric), even sizes (asymmetric), size 1 (no neighbours), size > C. */
    @ParameterizedTest(name = "size {0}")
    @ValueSource(ints = {1, 2, 3, 4, 5, 6, 7})
    public void testImageLrnMatchesSpec(int size) throws Exception {
        INDArray x = patterned(0.4, 2.5, 2, 5, 3, 3);
        assertLrnImport(x, size, true);
    }

    /** A single-row case where the channel count and window are small enough to read: [1, 4, 1, 1], size 2. */
    @Test
    public void testEvenSizeWindowIsAfterTheCentre() throws Exception {
        INDArray x = Nd4j.createFromArray(new float[]{1f, 2f, 3f, 4f}).reshape(1, 4, 1, 1);
        // size 2: window [c, c + 1]. c = 0 -> 1 + 4 = 5, c = 3 -> 16 (clipped).
        INDArray expected = Nd4j.createFromArray(new float[]{
                (float) (1.0 / Math.pow(BIAS + ALPHA / 2.0 * 5.0, BETA)),
                (float) (2.0 / Math.pow(BIAS + ALPHA / 2.0 * 13.0, BETA)),
                (float) (3.0 / Math.pow(BIAS + ALPHA / 2.0 * 25.0, BETA)),
                (float) (4.0 / Math.pow(BIAS + ALPHA / 2.0 * 16.0, BETA))}).reshape(1, 4, 1, 1);
        assertClose(expected, referenceLrn(x, 2), "reference vs hand-computed");
        assertLrnImport(x, 2, true);
    }

    /** Rank 3 (N, C, D), rank 5 (N, C, D1, D2, D3) and rank 2 (N, C): ONNX admits any rank >= 2, ONNX Runtime only 4-D. */
    @Test
    public void testNonImageRanksMatchSpec() throws Exception {
        assertLrnImport(patterned(1.1, 2.0, 2, 6, 4), 4, false);
        assertLrnImport(patterned(0.7, 1.5, 2, 6, 4), 3, false);
        assertLrnImport(patterned(0.2, 1.8, 1, 4, 2, 2, 3), 2, false);
        assertLrnImport(patterned(0.9, 1.2, 3, 5), 4, false);
    }

    /** size is a required integer attribute and must be >= 1. */
    @Test
    public void testInvalidSizeIsRejected() throws Exception {
        INDArray x = patterned(0.4, 2.5, 1, 3, 2, 2);
        File noSize = saveModel(lrnModel(x.shape(), null));
        assertThrows(Exception.class, () -> new OnnxFrameworkImporter()
                .runImport(noSize.getAbsolutePath(), Collections.singletonMap("X", x), false, false));
        File zeroSize = saveModel(lrnModel(x.shape(), 0L));
        assertThrows(Exception.class, () -> new OnnxFrameworkImporter()
                .runImport(zeroSize.getAbsolutePath(), Collections.singletonMap("X", x), false, false));
    }

    // ------------------------------------------------------------------ model

    private static Onnx.ModelProto lrnModel(long[] shape, Long size) {
        Onnx.NodeProto.Builder node = Onnx.NodeProto.newBuilder()
                .setOpType("LRN").setName("lrn")
                .addInput("X")
                .addOutput("Y")
                .addAttribute(floatAttr("alpha", ALPHA))
                .addAttribute(floatAttr("beta", BETA))
                .addAttribute(floatAttr("bias", BIAS));
        if (size != null) {
            node.addAttribute(intAttr("size", size));
        }
        Onnx.GraphProto graph = Onnx.GraphProto.newBuilder()
                .setName("lrn_import")
                .addNode(node.build())
                .addInput(makeValueInfo("X", DataType.FLOAT, shape))
                .addOutput(makeValueInfo("Y", DataType.FLOAT, null))
                .build();
        return Onnx.ModelProto.newBuilder()
                .setIrVersion(7)
                .setGraph(graph)
                .addOpsetImport(Onnx.OperatorSetIdProto.newBuilder().setDomain("").setVersion(DEFAULT_OPSET))
                .build();
    }

    private File saveModel(Onnx.ModelProto model) throws Exception {
        File modelFile = Files.createTempFile(tempDir, "lrn", ".onnx").toFile();
        Files.write(modelFile.toPath(), model.toByteArray());
        return modelFile;
    }

    // -------------------------------------------------------------- reference

    /** The ONNX LRN equation over axis 1 of x [N, C, ...], in double precision. */
    private static INDArray referenceLrn(INDArray x, int size) {
        long[] shape = x.shape();
        int n = (int) shape[0];
        int channels = (int) shape[1];
        int inner = (int) (x.length() / ((long) n * channels));
        INDArray flat = x.castTo(DataType.DOUBLE).reshape('c', n, channels, inner);
        int before = (size - 1) / 2;      // floor((size - 1) / 2)
        int after = size / 2;             // ceil((size - 1) / 2)
        INDArray out = Nd4j.create(DataType.FLOAT, n, channels, inner);
        for (int b = 0; b < n; b++) {
            for (int p = 0; p < inner; p++) {
                for (int c = 0; c < channels; c++) {
                    double squareSum = 0.0;
                    for (int k = Math.max(0, c - before); k <= Math.min(channels - 1, c + after); k++) {
                        double v = flat.getDouble(b, k, p);
                        squareSum += v * v;
                    }
                    double v = flat.getDouble(b, c, p);
                    out.putScalar(new long[]{b, c, p}, v / Math.pow(BIAS + (double) ALPHA / size * squareSum, BETA));
                }
            }
        }
        return out.reshape('c', shape);
    }

    // ------------------------------------------------------------- assertion

    private void assertLrnImport(INDArray x, int size, boolean checkOnnxRuntime) throws Exception {
        INDArray expected = referenceLrn(x, size);
        Map<String, INDArray> inputs = Collections.singletonMap("X", x);
        File modelFile = saveModel(lrnModel(x.shape(), (long) size));
        Nd4j.getExecutioner().commit();

        SameDiff sd = new OnnxFrameworkImporter().runImport(modelFile.getAbsolutePath(), inputs, false, false);
        assertLrnWindow(sd, size);
        Map<String, INDArray> actual = sd.output(inputs, "Y");
        assertClose(expected, actual.get("Y"), "imported Y, size " + size + ", shape " + shapeString(x));

        if (checkOnnxRuntime && onnxRuntimeSupportsSize(size)) {
            Map<String, INDArray> ort;
            try (OnnxRuntimeRunner runner = OnnxRuntimeRunner.builder()
                    .modelUri(modelFile.getAbsolutePath())
                    .build()) {
                ort = runner.exec(inputs);
            }
            assertClose(expected, ort.get("Y"), "ONNX Runtime Y, size " + size);
        }
    }

    /**
     * ONNX Runtime's CPU LRN kernel rejects an even size at session creation (lrn.h: {@code size_ % 2 == 1}), so it can
     * only cross-check odd windows; the spec reference covers every size.
     */
    private static boolean onnxRuntimeSupportsSize(int size) {
        return size % 2 == 1;
    }

    /**
     * The imported lrn op carries depthBefore = floor((size - 1) / 2), depthAfter = ceil((size - 1) / 2) only when it
     * differs (an odd size keeps the single-arg symmetric window the platform helpers take), and alpha / size.
     */
    private static void assertLrnWindow(SameDiff sd, int size) {
        List<LocalResponseNormalization> lrnOps = new ArrayList<>();
        for (SameDiffOp op : sd.getOps().values()) {
            DifferentialFunction function = op.getOp();
            if (function instanceof LocalResponseNormalization) {
                lrnOps.add((LocalResponseNormalization) function);
            }
        }
        assertEquals(1, lrnOps.size(), "exactly one lrn op for size " + size);
        LocalResponseNormalization lrn = lrnOps.get(0);
        long before = (size - 1) / 2;
        long after = size / 2;
        long[] expectedIArgs = before == after ? new long[]{before} : new long[]{before, after};
        assertArrayEquals(expectedIArgs, lrn.iArgs(), "lrn INT args for size " + size);
        double[] tArgs = lrn.tArgs();
        assertEquals(3, tArgs.length);
        assertEquals(BIAS, tArgs[0], 1e-6, "bias");
        assertEquals((double) ALPHA / size, tArgs[1], 1e-7, "alpha / size");
        assertEquals(BETA, tArgs[2], 1e-6, "beta");
    }

    private static void assertClose(INDArray expected, INDArray actual, String what) {
        assertNotNull(actual, what + " missing");
        assertArrayEquals(expected.shape(), actual.shape(), what + " shape");
        INDArray expectedFloat = expected.castTo(DataType.FLOAT);
        INDArray actualFloat = actual.castTo(DataType.FLOAT);
        List<String> mismatches = new ArrayList<>();
        for (long i = 0; i < expected.length(); i++) {
            double e = expectedFloat.getDouble(i);
            double a = actualFloat.getDouble(i);
            if (!(Math.abs(e - a) <= TOLERANCE)) {
                mismatches.add("[" + i + "] expected " + e + " got " + a);
            }
        }
        assertTrue(mismatches.isEmpty(), what + " values differ: " + mismatches);
    }

    private static String shapeString(INDArray x) {
        return Arrays.toString(x.shape());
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
