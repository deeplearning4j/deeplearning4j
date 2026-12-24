/* SPDX-License-Identifier: Apache-2.0 */
package org.eclipse.deeplearning4j.ggml.quantization;

import org.junit.jupiter.api.Named;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.common.tests.tags.TagNames;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.impl.transforms.custom.GGMLDequantize;
import org.nd4j.linalg.api.ops.impl.transforms.custom.GgmlQMatMul;
import org.nd4j.linalg.api.ops.impl.transforms.custom.GgmlQMatMulBp;
import org.nd4j.linalg.api.ops.impl.transforms.custom.GgmlQMatMulLora;
import org.nd4j.linalg.api.ops.impl.transforms.custom.GgmlQMatMulLoraBp;
import org.nd4j.linalg.factory.Nd4j;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.List;
import java.util.Map;
import java.util.Random;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assertions.fail;

/**
 * The GGML op family stores its result in any of the four floating storages of the output-dtype
 * codec ({@link GGMLDequantize#outputCode(DataType)}: FLOAT, HALF, BFLOAT16, DOUBLE) and reads
 * activations in any of them.
 *
 * <ul>
 *   <li><b>ggml_dequantize</b> decodes every GGML block format once, in float. A HALF or BFLOAT16 result
 *       is that float cast to the target and a DOUBLE result is that float widened, so each equals the
 *       FLOAT32 result cast to the target bit for bit.</li>
 *   <li><b>ggml_qmatmul</b> accumulates in FLOAT32, or in FLOAT64 when the activations or the output are
 *       DOUBLE. When both are narrower than DOUBLE it equals the FLOAT32 path cast to the output dtype bit
 *       for bit (the activations are exact in every storage); otherwise it matches a double-precision
 *       reference to double rounding error, which a FLOAT32 accumulator cannot reach.</li>
 *   <li><b>ggml_qmatmul_lora</b> forms the LoRA delta in the activations' dtype and adds it into the
 *       output's dtype; the data makes the delta exact in every storage.</li>
 *   <li><b>ggml_qmatmul_bp</b> and <b>ggml_qmatmul_lora_bp</b> work in FLOAT32, or FLOAT64 when an input is
 *       DOUBLE (qmatmul_bp), and in the activations' dtype (qmatmul_lora_bp).</li>
 * </ul>
 *
 * <pre>
 * cd /home/agibsonccc/Documents/GitHub/deeplearning4j/platform-tests &amp;&amp; \
 *   /home/agibsonccc/dev-apps/mvn/bin/mvn test -Dbackend.artifactId=nd4j-native \
 *   -Dtest=GgmlOutputDtypeParityTest,GgmlBlockDecodeTest 2&gt;&amp;1 | tee /tmp/ggml-output-dtype.log
 * </pre>
 */
@Tag(TagNames.CUSTOM_FUNCTIONALITY)
class GgmlOutputDtypeParityTest {

    private static final DataType[] FLOATS = {DataType.FLOAT, DataType.HALF, DataType.BFLOAT16, DataType.DOUBLE};

    private static final int Q4_0 = 0;
    private static final int Q8_0 = 4;
    private static final int Q4_K = 8;
    private static final int Q5_K = 9;
    private static final int Q6_K = 10;

    /** Packed bytes per block, indexed by GGML quant type. */
    private static final int[] BYTES = {18, 20, 22, 24, 34, 36, 84, 110, 144, 176, 210, 292,
            66, 74, 98, 50, 18, 110, 82, 136, 56, 54, 66};
    private static final String[] FORMATS = {"q4_0", "q4_1", "q5_0", "q5_1", "q8_0", "q8_1",
            "q2_K", "q3_K", "q4_K", "q5_K", "q6_K", "q8_K", "iq2_xxs", "iq2_xs", "iq3_xxs",
            "iq1_s", "iq4_nl", "iq3_s", "iq2_s", "iq4_xs", "iq1_m", "tq1_0", "tq2_0"};

    private static int elements(int format) {
        return format <= 5 || format == 16 ? 32 : 256;
    }

    // ─── Cases ───────────────────────────────────────────────────────────────

    static final class DequantizeCase {
        final int format;
        final DataType type;

        DequantizeCase(int format, DataType type) {
            this.format = format;
            this.type = type;
        }
    }

    static final class MatMulCase {
        final int format;
        final DataType activations;
        final DataType output;
        final boolean rank3;

        MatMulCase(int format, DataType activations, DataType output, boolean rank3) {
            this.format = format;
            this.activations = activations;
            this.output = output;
            this.rank3 = rank3;
        }

        String label() {
            return FORMATS[format] + " act=" + activations + " out=" + output + (rank3 ? " rank3" : "");
        }
    }

    static final class BpCase {
        final int format;
        final DataType activations;
        final DataType gradient;

        BpCase(int format, DataType activations, DataType gradient) {
            this.format = format;
            this.activations = activations;
            this.gradient = gradient;
        }

        String label() {
            return FORMATS[format] + " act=" + activations + " grad=" + gradient;
        }
    }

    static Stream<Arguments> dequantizeCases() {
        List<Arguments> cases = new ArrayList<>();
        for (int format = 0; format < FORMATS.length; format++) {
            for (DataType type : FLOATS) {
                cases.add(Arguments.of(Named.of(FORMATS[format] + " -> " + type, new DequantizeCase(format, type))));
            }
        }
        return cases.stream();
    }

    static Stream<Arguments> matMulCases() {
        List<Arguments> cases = new ArrayList<>();
        for (int format : new int[]{Q8_0, Q4_K, Q6_K}) {
            addMatMulCases(cases, format, false);
        }
        addMatMulCases(cases, Q8_0, true);
        return cases.stream();
    }

    static Stream<Arguments> loraCases() {
        List<Arguments> cases = new ArrayList<>();
        addMatMulCases(cases, Q8_0, false);
        return cases.stream();
    }

    private static void addMatMulCases(List<Arguments> cases, int format, boolean rank3) {
        for (DataType activations : FLOATS) {
            for (DataType output : FLOATS) {
                MatMulCase c = new MatMulCase(format, activations, output, rank3);
                cases.add(Arguments.of(Named.of(c.label(), c)));
            }
        }
    }

    static Stream<Arguments> bpCases() {
        List<Arguments> cases = new ArrayList<>();
        for (int format : new int[]{Q8_0, Q4_K, Q6_K}) {
            for (DataType activations : FLOATS) {
                for (DataType gradient : FLOATS) {
                    BpCase c = new BpCase(format, activations, gradient);
                    cases.add(Arguments.of(Named.of(c.label(), c)));
                }
            }
        }
        return cases.stream();
    }

    static Stream<Arguments> loraBpCases() {
        List<Arguments> cases = new ArrayList<>();
        for (DataType activations : FLOATS) {
            cases.add(Arguments.of(Named.of("act=" + activations, activations)));
        }
        return cases.stream();
    }

    // ─── ggml_dequantize ─────────────────────────────────────────────────────

    @ParameterizedTest
    @MethodSource("dequantizeCases")
    void dequantizeMatchesFloat32Path(DequantizeCase c) {
        int numBlocks = 3;
        long[] shape = {numBlocks, elements(c.format)};
        byte[] packed = randomBlocks(c.format, numBlocks, new Random(1000L + c.format));
        String label = FORMATS[c.format] + " -> " + c.type;
        try (INDArray raw = Nd4j.createFromArray(packed);
             INDArray f32 = Nd4j.exec(new GGMLDequantize(raw, c.format, DataType.FLOAT, shape))[0];
             INDArray actual = Nd4j.exec(new GGMLDequantize(raw, c.format, c.type, shape))[0]) {
            assertEquals(DataType.FLOAT, f32.dataType(), label + ": FLOAT32 path dtype");
            assertEquals(c.type, actual.dataType(), label + ": output dtype");
            assertArrayEquals(shape, actual.shape(), label + ": output shape");

            double[] baseline = values(f32);
            boolean anyNonZero = false;
            for (int i = 0; i < baseline.length; i++) {
                assertTrue(!Double.isNaN(baseline[i]) && !Double.isInfinite(baseline[i]),
                        label + ": the FLOAT32 decode of the generated blocks is not finite at element " + i);
                anyNonZero |= baseline[i] != 0.0;
            }
            assertTrue(anyNonZero, label + ": the generated blocks decode to all zeros");

            double[] got = values(actual);
            assertIdentical(values(f32.castTo(c.type)), got, label + " vs the FLOAT32 path cast to " + c.type);
            if (c.type == DataType.DOUBLE) {
                assertIdentical(baseline, got, label + " vs the FLOAT32 path values");
            }
        }
    }

    // ─── ggml_qmatmul ────────────────────────────────────────────────────────

    @ParameterizedTest
    @MethodSource("matMulCases")
    void qmatmulMatchesFloat32Path(MatMulCase c) {
        final int rows = 6;
        final int n = 5;
        final int k = 256;
        long[] activationShape = c.rank3 ? new long[]{2, 3, k} : new long[]{rows, k};
        long[] outputShape = c.rank3 ? new long[]{2, 3, n} : new long[]{rows, n};
        Random rng = new Random(0x6D71L + c.format);
        byte[] packed = randomBlocks(c.format, n * k / elements(c.format), rng);
        double[] a = eighths(rows * k, rng);
        String label = c.label();

        try (INDArray packedArr = Nd4j.createFromArray(packed);
             INDArray weights = Nd4j.exec(new GGMLDequantize(packedArr, c.format, DataType.FLOAT, new long[]{n, k}))[0];
             INDArray f32Path = GgmlQMatMul.exec(tensor(a, DataType.FLOAT, activationShape), packedArr,
                     c.format, n, k, GgmlQMatMul.OUTPUT_FLOAT32);
             INDArray actual = GgmlQMatMul.exec(tensor(a, c.activations, activationShape), packedArr,
                     c.format, n, k, GGMLDequantize.outputCode(c.output))) {
            assertEquals(DataType.FLOAT, f32Path.dataType(), label + ": FLOAT32 path dtype");
            assertEquals(c.output, actual.dataType(), label + ": output dtype");
            assertArrayEquals(outputShape, actual.shape(), label + ": output shape");

            double[][] reference = product(a, transpose(values(weights), n, k), rows, k, n);
            double[] got = values(actual);
            double[] f32Cast = values(f32Path.castTo(c.output));
            boolean doubleAccumulation = c.activations == DataType.DOUBLE || c.output == DataType.DOUBLE;
            if (!doubleAccumulation) {
                assertIdentical(f32Cast, got, label + " vs the FLOAT32 path cast to " + c.output);
            }

            double accumulation = doubleAccumulation ? 1e-11 : 3e-5;
            double[] toReference = new double[got.length];
            double[] toFloat32Path = new double[got.length];
            for (int i = 0; i < got.length; i++) {
                double roundOff = epsilon(c.output) * Math.abs(reference[0][i]);
                toReference[i] = accumulation * reference[1][i] + roundOff + floor(c.output);
                toFloat32Path[i] = 3e-5 * reference[1][i]
                        + 2 * epsilon(c.output) * Math.max(Math.abs(reference[0][i]), Math.abs(f32Cast[i]))
                        + floor(c.output);
            }
            assertClose(reference[0], got, toReference, label + " vs the double-precision reference");
            assertClose(f32Cast, got, toFloat32Path, label + " vs the FLOAT32 path");
        }
    }

    @Test
    void multiRowWarpDecodeAndQ5kQ40Parity() {
        // Exercises multi-row BM-tiled warp decode (BM=1, BM=2, BM=4 exact and tail rows)
        // plus M=16 prefill dequantization across Q4_0, Q8_0, Q4_K, Q5_K, and Q6_K with
        // non-multiple-of-4 N=19 to cover partial warp blocks as well.
        final int[] formats = {Q4_0, Q8_0, Q4_K, Q5_K, Q6_K};
        final int[] mValues = {1, 2, 3, 5, 7, 16};
        final int n = 19;
        final int k = 512;
        Random rng = new Random(0x5B4056L);
        for (int format : formats) {
            byte[] packed = randomBlocks(format, n * k / elements(format), rng);
            try (INDArray packedArr = Nd4j.createFromArray(packed);
                 INDArray weights = Nd4j.exec(new GGMLDequantize(packedArr, format, DataType.FLOAT, new long[]{n, k}))[0];
                 INDArray weightsT = weights.transpose().dup('c')) {
                for (int m : mValues) {
                    float[] actData = new float[m * k];
                    for (int i = 0; i < actData.length; i++) {
                        actData[i] = (float) (rng.nextGaussian() * 0.25);
                    }
                    try (INDArray act = Nd4j.create(actData, new long[]{m, k}, DataType.FLOAT);
                         INDArray ref = act.mmul(weightsT);
                         INDArray actual = GgmlQMatMul.exec(act, packedArr, format, n, k, GgmlQMatMul.OUTPUT_FLOAT32)) {
                        assertArrayEquals(new long[]{m, n}, actual.shape(),
                                "format=" + format + " M=" + m + " shape mismatch");
                        float[] expected = ref.data().asFloat();
                        float[] got = actual.data().asFloat();
                        double maxDiff = 0.0;
                        for (int i = 0; i < expected.length; i++) {
                            assertTrue(Float.isFinite(got[i]),
                                    "non-finite output for format=" + format + " M=" + m + " at " + i);
                            double diff = Math.abs(expected[i] - got[i]);
                            if (diff > maxDiff) maxDiff = diff;
                        }
                        assertTrue(maxDiff <= 1e-3,
                                "format=" + format + " M=" + m + " maxDiff=" + maxDiff);
                    }
                }
            }
        }
    }

    @Test
    void q4kLargeMPrefillMatchesReference() {
        // Exercises warp-cooperative Q4_K dense dequantization + FP16 Tensor Core prefill GEMM
        // (M >= 64 with cublasTf32Enabled=true) on CUDA, exact FP32 cuBLAS (cublasTf32Enabled=false),
        // and L2-tiled SGEMM prefill on CPU (x86_64 and ARM64).
        final int m = 256;
        final int n = 512;
        final int k = 1024;
        Random rng = new Random(0x4B256L);
        byte[] packed = randomBlocks(Q4_K, n * k / elements(Q4_K), rng);
        float[] actArr = new float[m * k];
        for (int i = 0; i < actArr.length; i++) {
            actArr[i] = (float) (rng.nextGaussian() * 0.25);
        }

        var env = Nd4j.getEnvironment();
        boolean isCuda = Nd4j.backends().isCudaAvailable();
        boolean prevTf32 = isCuda && env.cublasTf32Enabled();
        try (INDArray packedArr = Nd4j.createFromArray(packed);
             INDArray act = Nd4j.create(actArr, new long[]{m, k}, DataType.FLOAT);
             INDArray weights = Nd4j.exec(new GGMLDequantize(packedArr, Q4_K, DataType.FLOAT, new long[]{n, k}))[0];
             INDArray ref = act.mmul(weights.transpose())) {
            float[] expected = ref.data().asFloat();

            // Exact FP32 path (cublasTf32Enabled=false)
            if (isCuda) {
                env.setCublasTf32Enabled(false);
            }
            try (INDArray actualExact = GgmlQMatMul.exec(act, packedArr, Q4_K, n, k, GgmlQMatMul.OUTPUT_FLOAT32)) {
                assertArrayEquals(new long[]{m, n}, actualExact.shape(), "q4k large-M exact shape");
                float[] got = actualExact.data().asFloat();
                double maxDiff = 0.0;
                for (int i = 0; i < expected.length; i++) {
                    double d = Math.abs(expected[i] - got[i]);
                    if (d > maxDiff) maxDiff = d;
                }
                assertTrue(maxDiff <= 1e-3, "q4k large-M exact FP32 maxDiff=" + maxDiff);
            }

            // FP16 Tensor Core prefill path (cublasTf32Enabled=true on CUDA sm_80+)
            if (isCuda) {
                // Compute both the exact FP16-rounded-input / FP32-accumulated reference and
                // the L1 condition-number bound under exact FP32 (without mutating act/weights:
                // Nd4j.math().abs(x) executes in-place on its input).
                float[] expectedFp16;
                float[] l1Norm;
                try (INDArray actHalf = act.castTo(DataType.HALF);
                     INDArray actHalfF32 = actHalf.castTo(DataType.FLOAT);
                     INDArray wHalf = weights.castTo(DataType.HALF);
                     INDArray wHalfF32 = wHalf.castTo(DataType.FLOAT);
                     INDArray refFp16 = actHalfF32.mmul(wHalfF32.transpose());
                     INDArray actDup = act.dup();
                     INDArray wDup = weights.dup();
                     INDArray absRef = Nd4j.math().abs(actDup).mmul(Nd4j.math().abs(wDup).transpose())) {
                    expectedFp16 = refFp16.data().asFloat();
                    l1Norm = absRef.data().asFloat();
                }

                env.setCublasTf32Enabled(true);
                try (INDArray actualTc = GgmlQMatMul.exec(act, packedArr, Q4_K, n, k, GgmlQMatMul.OUTPUT_FLOAT32)) {
                    assertArrayEquals(new long[]{m, n}, actualTc.shape(), "q4k large-M TC shape");
                    float[] got = actualTc.data().asFloat();
                    double maxRatio = 0.0;
                    double maxAbsExact = 0.0;
                    double maxAbsFp16 = 0.0;
                    for (int i = 0; i < expected.length; i++) {
                        assertTrue(Float.isFinite(got[i]), "non-finite TC output at " + i);
                        double diffExact = Math.abs(expected[i] - got[i]);
                        double diffFp16 = Math.abs(expectedFp16[i] - got[i]);
                        if (diffExact > maxAbsExact) maxAbsExact = diffExact;
                        if (diffFp16 > maxAbsFp16) maxAbsFp16 = diffFp16;
                        double bound = 2.0 * epsilon(DataType.HALF) * l1Norm[i] + 1e-3;
                        double ratio = diffExact / bound;
                        if (ratio > maxRatio) maxRatio = ratio;
                    }
                    assertTrue(maxRatio <= 1.0,
                            "q4k large-M FP16 Tensor Core maxRatio=" + maxRatio
                                    + " maxAbsExact=" + maxAbsExact + " maxAbsFp16=" + maxAbsFp16);
                    // Whole matrix must match either the FP16-input/FP32-accum reference (sm_80+ TC path)
                    // or exact FP32 (pre-sm_80 / ZLUDA fallback) to FP32 accumulation precision.
                    assertTrue(maxAbsFp16 <= 1e-3 || maxAbsExact <= 1e-3,
                            "q4k large-M FP16 Tensor Core drifted from both FP16-input/FP32-accum and FP32 references: "
                                    + "maxAbsFp16=" + maxAbsFp16 + " maxAbsExact=" + maxAbsExact);
                }
            }
        } finally {
            if (isCuda) {
                env.setCublasTf32Enabled(prevTf32);
            }
        }
    }

    @Test
    void q4kAndQ6kLargeMHalfPrefillFp8MatchesReference() {
        // Exercises sm_89+ FP8 W8A8 prefill (Q4_K/Q6_K -> FP8 per-row + HALF act -> FP8 per-row
        // + Tier-1 OUTER_VEC_32F or Tier-2 ltMatmulFp8RawFp32 + ggmlApplyOuterScaleKernel)
        // across both in-place FLOAT32 output and stripped HALF output.
        final int m = 128;
        final int n = 512;
        final int k = 1024;
        var env = Nd4j.getEnvironment();
        boolean isCuda = Nd4j.backends().isCudaAvailable();
        boolean prevTf32 = isCuda && env.cublasTf32Enabled();
        try {
            if (isCuda) {
                env.setCublasTf32Enabled(true);
            }
            for (int format : new int[]{Q4_K, Q6_K}) {
                Random rng = new Random(0xF800L + format);
                byte[] packed = randomBlocks(format, n * k / elements(format), rng);
                float[] actArr = new float[m * k];
                for (int i = 0; i < actArr.length; i++) {
                    actArr[i] = (float) (rng.nextGaussian() * 0.25);
                }
                try (INDArray packedArr = Nd4j.createFromArray(packed);
                     INDArray actF32 = Nd4j.create(actArr, new long[]{m, k}, DataType.FLOAT);
                     INDArray actHalf = actF32.castTo(DataType.HALF);
                     INDArray weights = Nd4j.exec(new GGMLDequantize(packedArr, format, DataType.FLOAT, new long[]{n, k}))[0];
                     INDArray ref = actHalf.castTo(DataType.FLOAT).mmul(weights.transpose())) {
                    float[] expected = ref.data().asFloat();
                    for (int outCode : new int[]{GgmlQMatMul.OUTPUT_FLOAT32, GgmlQMatMul.OUTPUT_FLOAT16}) {
                        try (INDArray actual = GgmlQMatMul.exec(actHalf, packedArr, format, n, k, outCode);
                             INDArray actualF32 = actual.dataType() == DataType.FLOAT ? actual : actual.castTo(DataType.FLOAT)) {
                            assertArrayEquals(new long[]{m, n}, actual.shape());
                            float[] got = actualF32.data().asFloat();
                            double dot = 0.0, normExp = 0.0, normGot = 0.0, sqErr = 0.0;
                            for (int i = 0; i < expected.length; i++) {
                                assertTrue(Float.isFinite(got[i]), "non-finite FP8 prefill output at " + i);
                                double e = expected[i];
                                double g = got[i];
                                dot += e * g;
                                normExp += e * e;
                                normGot += g * g;
                                double d = e - g;
                                sqErr += d * d;
                            }
                            double cos = dot / (Math.sqrt(normExp) * Math.sqrt(normGot) + 1e-12);
                            double relRmse = Math.sqrt(sqErr) / (Math.sqrt(normExp) + 1e-12);
                            assertTrue(cos >= 0.995,
                                    "format=" + format + " outCode=" + outCode + " cosine=" + cos + " relRmse=" + relRmse);
                            assertTrue(relRmse <= 0.08,
                                    "format=" + format + " outCode=" + outCode + " relRmse=" + relRmse + " cosine=" + cos);
                        }
                    }
                }
            }
        } finally {
            if (isCuda) {
                env.setCublasTf32Enabled(prevTf32);
            }
        }
    }

    // ─── ggml_qmatmul_lora ───────────────────────────────────────────────────

    @ParameterizedTest
    @MethodSource("loraCases")
    void qmatmulLoraMatchesReference(MatMulCase c) {
        final int rows = 3;
        final int n = 4;
        final int k = 64;
        final int rank = 2;
        final double scaling = 0.5;
        Random rng = new Random(0x4C0AL);
        byte[] packed = randomBlocks(Q8_0, n * k / elements(Q8_0), rng);
        // Entries of -1, 0 and 1 keep every LoRA intermediate a small integer, exact in every storage.
        double[] a = trits(rows * k, rng);
        double[] loraA = trits(rank * k, rng);
        double[] loraB = trits(n * rank, rng);
        String label = "lora " + c.label();

        try (INDArray packedArr = Nd4j.createFromArray(packed);
             INDArray weights = Nd4j.exec(new GGMLDequantize(packedArr, Q8_0, DataType.FLOAT, new long[]{n, k}))[0];
             INDArray actual = GgmlQMatMulLora.exec(tensor(a, c.activations, rows, k), packedArr,
                     tensor(loraA, c.activations, rank, k), tensor(loraB, c.activations, n, rank),
                     scaling, Q8_0, n, k, GGMLDequantize.outputCode(c.output))) {
            assertEquals(c.output, actual.dataType(), label + ": output dtype");
            assertArrayEquals(new long[]{rows, n}, actual.shape(), label + ": output shape");

            double[][] base = product(a, transpose(values(weights), n, k), rows, k, n);
            double[] temp = product(a, transpose(loraA, rank, k), rows, k, rank)[0];
            double[] delta = product(temp, transpose(loraB, n, rank), rows, rank, n)[0];
            double[] got = values(actual);
            boolean doubleAccumulation = c.activations == DataType.DOUBLE || c.output == DataType.DOUBLE;
            double accumulation = doubleAccumulation ? 1e-11 : 3e-5;
            double[] expected = new double[got.length];
            double[] tolerance = new double[got.length];
            for (int i = 0; i < got.length; i++) {
                expected[i] = base[0][i] + scaling * delta[i];
                // The base result is rounded into the output storage, then the delta is added and the sum rounded.
                tolerance[i] = accumulation * base[1][i]
                        + epsilon(c.output) * (Math.abs(base[0][i]) + Math.abs(expected[i])) + floor(c.output);
            }
            assertClose(expected, got, tolerance, label + " vs the double-precision reference");

            if (c.output == DataType.FLOAT && c.activations != DataType.DOUBLE) {
                try (INDArray f32Path = GgmlQMatMulLora.exec(tensor(a, DataType.FLOAT, rows, k), packedArr,
                        tensor(loraA, DataType.FLOAT, rank, k), tensor(loraB, DataType.FLOAT, n, rank),
                        scaling, Q8_0, n, k, GgmlQMatMul.OUTPUT_FLOAT32)) {
                    assertIdentical(values(f32Path), got, label + " vs the FLOAT32 path");
                }
            }
        }
    }

    // ─── ggml_qmatmul_bp ─────────────────────────────────────────────────────

    @ParameterizedTest
    @MethodSource("bpCases")
    void qmatmulBpMatchesReference(BpCase c) {
        final int rows = 3;
        final int n = 5;
        final int k = 256;
        Random rng = new Random(0xB9L + c.format);
        byte[] packed = randomBlocks(c.format, n * k / elements(c.format), rng);
        double[] a = eighths(rows * k, rng);
        double[] gradient = eighths(rows * n, rng);
        DataType expectedType = c.activations == DataType.DOUBLE || c.gradient == DataType.DOUBLE
                ? DataType.DOUBLE : DataType.FLOAT;
        String label = "bp " + c.label();

        assertEquals(Collections.singletonList(expectedType),
                new GgmlQMatMulBp().calculateOutputDataTypes(Arrays.asList(c.activations, DataType.INT8, c.gradient)),
                label + ": declared output dtype");

        try (INDArray packedArr = Nd4j.createFromArray(packed);
             INDArray weights = Nd4j.exec(new GGMLDequantize(packedArr, c.format, DataType.FLOAT, new long[]{n, k}))[0];
             INDArray actual = GgmlQMatMulBp.exec(tensor(a, c.activations, rows, k), packedArr,
                     tensor(gradient, c.gradient, rows, n), c.format, n, k)) {
            assertEquals(expectedType, actual.dataType(), label + ": output dtype");
            assertArrayEquals(new long[]{rows, k}, actual.shape(), label + ": output shape");

            double[][] reference = product(gradient, values(weights), rows, n, k);
            double[] got = values(actual);
            double[] tolerance = new double[got.length];
            for (int i = 0; i < got.length; i++) {
                tolerance[i] = accumulationTolerance(expectedType, n) * reference[1][i]
                        + epsilon(expectedType) * Math.abs(reference[0][i]) + floor(expectedType);
            }
            assertClose(reference[0], got, tolerance, label + " vs the double-precision reference");
        }
    }

    // ─── ggml_qmatmul_lora_bp ────────────────────────────────────────────────

    @ParameterizedTest
    @MethodSource("loraBpCases")
    void qmatmulLoraBpMatchesReference(DataType type) {
        final int rows = 4;
        final int n = 8;
        final int k = 64;
        final int rank = 2;
        final double scaling = 0.5;
        Random rng = new Random(0x10BAL);
        byte[] packed = randomBlocks(Q8_0, n * k / elements(Q8_0), rng);
        double[] a = trits(rows * k, rng);
        double[] loraA = trits(rank * k, rng);
        double[] loraB = trits(n * rank, rng);
        double[] gradient = trits(rows * n, rng);
        String label = "lora_bp act=" + type;

        try (INDArray packedArr = Nd4j.createFromArray(packed);
             INDArray weights = Nd4j.exec(new GGMLDequantize(packedArr, Q8_0, DataType.FLOAT, new long[]{n, k}))[0]) {
            INDArray[] grads = GgmlQMatMulLoraBp.exec(tensor(a, type, rows, k), packedArr,
                    tensor(loraA, type, rank, k), tensor(loraB, type, n, rank), tensor(gradient, type, rows, n),
                    scaling, Q8_0, n, k);
            assertEquals(3, grads.length, label + ": output count");
            long[][] shapes = {{rows, k}, {rank, k}, {n, rank}};
            for (int i = 0; i < 3; i++) {
                assertEquals(type, grads[i].dataType(), label + ": output " + i + " dtype");
                assertArrayEquals(shapes[i], grads[i].shape(), label + ": output " + i + " shape");
            }

            // The dequantized weight is stored in the activations' dtype.
            double[] stored = values(weights.castTo(type));
            double[] temp = product(gradient, loraB, rows, n, rank)[0];
            double[][] base = product(gradient, stored, rows, n, k);
            double[] loraPart = product(temp, loraA, rows, rank, k)[0];
            double[] expectedA = new double[rows * k];
            double[] toleranceA = new double[rows * k];
            for (int i = 0; i < expectedA.length; i++) {
                expectedA[i] = base[0][i] + scaling * loraPart[i];
                toleranceA[i] = accumulationTolerance(type, n) * base[1][i]
                        + 2 * epsilon(type) * Math.abs(expectedA[i]) + floor(type);
            }
            assertClose(expectedA, values(grads[0]), toleranceA, label + ": dActivations");

            double[] expectedLoraA = scaled(product(transpose(temp, rows, rank), a, rank, rows, k)[0], scaling);
            assertIdentical(expectedLoraA, values(grads[1]), label + ": dLoraA");

            double[] actLoraOut = product(a, transpose(loraA, rank, k), rows, k, rank)[0];
            double[] expectedLoraB = scaled(product(transpose(gradient, rows, n), actLoraOut, n, rows, rank)[0], scaling);
            assertIdentical(expectedLoraB, values(grads[2]), label + ": dLoraB");
        }
    }

    // ─── A FLOAT64 SameDiff graph ────────────────────────────────────────────

    /**
     * A graph whose activations and adapters are DOUBLE keeps DOUBLE through the fused LoRA op, its backward
     * ops and their gradients (nothing is narrowed to FLOAT), and the gradients equal those of the dense graph
     * built from the same dequantized weight.
     */
    @Test
    void doubleGraphKeepsGradientsDouble() {
        final int rows = 4;
        final int n = 8;
        final int k = 64;
        final int rank = 3;
        final double scaling = 1.5;
        Random rng = new Random(0xD0B1EL);
        byte[] packed = randomBlocks(Q8_0, n * k / elements(Q8_0), rng);
        INDArray actInit = tensor(eighths(rows * k, rng), DataType.DOUBLE, rows, k);
        INDArray loraAInit = tensor(eighths(rank * k, rng), DataType.DOUBLE, rank, k);
        INDArray loraBInit = tensor(eighths(n * rank, rng), DataType.DOUBLE, n, rank);

        try (INDArray packedArr = Nd4j.createFromArray(packed);
             INDArray weights = Nd4j.exec(new GGMLDequantize(packedArr, Q8_0, DataType.FLOAT, new long[]{n, k}))[0]) {
            SameDiff ref = SameDiff.create();
            SDVariable rAct = ref.var("act", actInit.dup());
            SDVariable rWf = ref.constant("Wf", weights.castTo(DataType.DOUBLE).dup());
            SDVariable rLoraA = ref.var("loraA", loraAInit.dup());
            SDVariable rLoraB = ref.var("loraB", loraBInit.dup());
            SDVariable rBase = ref.mmul(rAct, ref.transpose(rWf));
            SDVariable rAfterA = ref.mmul(rAct, ref.transpose(rLoraA));
            SDVariable rAfterB = ref.mmul(rAfterA, ref.transpose(rLoraB));
            SDVariable rOut = rBase.add(rAfterB.mul(scaling));
            ref.setLossVariables(rOut.sum().name());
            Map<String, INDArray> refGrads = ref.calculateGradients(null, rAct.name(), rLoraA.name(), rLoraB.name());

            SameDiff q = SameDiff.create();
            SDVariable qAct = q.var("act", actInit.dup());
            SDVariable qPacked = q.constant("packedW", packedArr.dup());
            SDVariable qLoraA = q.var("loraA", loraAInit.dup());
            SDVariable qLoraB = q.var("loraB", loraBInit.dup());
            SDVariable qOut = new GgmlQMatMulLora(q, qAct, qPacked, qLoraA, qLoraB, scaling, Q8_0, n, k,
                    GgmlQMatMul.OUTPUT_FLOAT64).outputVariables()[0];
            assertEquals(DataType.DOUBLE, qOut.dataType(), "fused LoRA output dtype");
            q.setLossVariables(qOut.sum().name());
            Map<String, INDArray> qGrads = q.calculateGradients(null, qAct.name(), qLoraA.name(), qLoraB.name());

            String[] names = {"act", "loraA", "loraB"};
            for (String name : names) {
                INDArray expected = refGrads.get(name);
                INDArray actual = qGrads.get(name);
                assertEquals(DataType.DOUBLE, actual.dataType(), name + " gradient dtype");
                assertArrayEquals(expected.shape(), actual.shape(), name + " gradient shape");
                double[] want = values(expected);
                double[] got = values(actual);
                double[] tolerance = new double[want.length];
                for (int i = 0; i < want.length; i++) {
                    tolerance[i] = 1e-9 * Math.max(1.0, Math.abs(want[i]));
                }
                assertClose(want, got, tolerance, name + " gradient vs the dense DOUBLE graph");
            }
        }
    }

    // ─── Java codec mirror ───────────────────────────────────────────────────

    @Test
    void javaCodecMirrorsTheNativeCodes() {
        assertEquals(0, GGMLDequantize.outputCode(DataType.FLOAT));
        assertEquals(1, GGMLDequantize.outputCode(DataType.HALF));
        assertEquals(2, GGMLDequantize.outputCode(DataType.BFLOAT16));
        assertEquals(3, GGMLDequantize.outputCode(DataType.DOUBLE));
        for (DataType type : FLOATS) {
            assertEquals(type, GGMLDequantize.outputDataType(GGMLDequantize.outputCode(type)));
        }
        assertEquals(GGMLDequantize.OUTPUT_F32, GgmlQMatMul.OUTPUT_FLOAT32);
        assertEquals(GGMLDequantize.OUTPUT_F16, GgmlQMatMul.OUTPUT_FLOAT16);
        assertEquals(GGMLDequantize.OUTPUT_BF16, GgmlQMatMul.OUTPUT_BFLOAT16);
        assertEquals(GGMLDequantize.OUTPUT_F64, GgmlQMatMul.OUTPUT_FLOAT64);

        assertThrows(IllegalArgumentException.class, () -> GGMLDequantize.outputCode(DataType.FLOAT8));
        assertThrows(IllegalArgumentException.class, () -> GGMLDequantize.outputCode(DataType.INT));
        assertThrows(IllegalArgumentException.class, () -> GGMLDequantize.outputDataType(4));
        assertThrows(IllegalArgumentException.class, () -> GGMLDequantize.outputDataType(-1));
    }

    @Test
    void qmatmulOpsDeclareTheCodecOutputType() {
        INDArray activations = Nd4j.zeros(DataType.FLOAT, 1, 32);
        INDArray packed = Nd4j.zeros(DataType.INT8, 34);
        INDArray loraA = Nd4j.zeros(DataType.FLOAT, 1, 32);
        INDArray loraB = Nd4j.zeros(DataType.FLOAT, 1, 1);
        List<DataType> qmatmulInputs = Arrays.asList(DataType.FLOAT, DataType.INT8);
        List<DataType> loraInputs = Arrays.asList(DataType.FLOAT, DataType.INT8, DataType.FLOAT, DataType.FLOAT);
        for (DataType type : FLOATS) {
            int code = GGMLDequantize.outputCode(type);
            assertEquals(Collections.singletonList(type),
                    new GgmlQMatMul(activations, packed, Q8_0, 1L, 32L, code).calculateOutputDataTypes(qmatmulInputs),
                    "ggml_qmatmul " + type);
            assertEquals(Collections.singletonList(type),
                    new GgmlQMatMulLora(activations, packed, loraA, loraB, 1.0, Q8_0, 1L, 32L, code)
                            .calculateOutputDataTypes(loraInputs),
                    "ggml_qmatmul_lora " + type);
        }
        assertThrows(IllegalArgumentException.class, () ->
                new GgmlQMatMul(activations, packed, Q8_0, 1L, 32L, 4).calculateOutputDataTypes(qmatmulInputs));
        assertThrows(IllegalArgumentException.class, () ->
                GgmlQMatMul.exec(activations, packed, Q8_0, 1L, 32L, 4));
    }

    // ─── Packed block generation ─────────────────────────────────────────────

    /** {@code numBlocks} blocks of a GGML format: random packed bytes whose scale fields are finite. */
    private static byte[] randomBlocks(int format, int numBlocks, Random rng) {
        int size = BYTES[format];
        byte[] packed = new byte[size * numBlocks];
        rng.nextBytes(packed);
        for (int block = 0; block < numBlocks; block++) {
            finiteScales(packed, block * size, format, rng);
        }
        return packed;
    }

    /** Overwrites the floating scale fields of one block (layouts of ggml-common.h block_&lt;format&gt;). */
    private static void finiteScales(byte[] buf, int base, int format, Random rng) {
        switch (format) {
            case 1: case 3: case 5: case 8: case 9:
                // d at 0, then m (q4_1, q5_1), s (q8_1) or dmin (q4_K, q5_K) at 2
                putHalf(buf, base, scale(rng));
                putHalf(buf, base + 2, scale(rng));
                break;
            case 6:
                // q2_K: d and dmin trail the 16 scales and 64 quants
                putHalf(buf, base + 80, scale(rng));
                putHalf(buf, base + 82, scale(rng));
                break;
            case 7:
                putHalf(buf, base + 108, scale(rng));
                break;
            case 10:
                putHalf(buf, base + 208, scale(rng));
                break;
            case 11:
                // q8_K: a float32 d leads the block
                putFloat(buf, base, scale(rng));
                break;
            case 20: {
                // iq1_m: the fp16 scale is spread over the high nibbles of the four 16-bit scale words
                int bits = halfBits(scale(rng));
                for (int part = 0; part < 4; part++) {
                    int at = base + 49 + 2 * part;
                    buf[at] = (byte) ((buf[at] & 0x0F) | (((bits >> (4 * part)) & 0x0F) << 4));
                }
                break;
            }
            case 21:
                putHalf(buf, base + 52, scale(rng));
                break;
            case 22:
                putHalf(buf, base + 64, scale(rng));
                break;
            default:
                // q4_0, q5_0, q8_0, iq2_xxs .. iq4_xs: d at 0
                putHalf(buf, base, scale(rng));
                break;
        }
    }

    private static float scale(Random rng) {
        return 0.005f + rng.nextFloat() * 0.01f;
    }

    /** fp16 bits of a float in the normal half range. */
    private static int halfBits(float value) {
        int bits = Float.floatToIntBits(value);
        int exponent = ((bits >>> 23) & 0xFF) - 127 + 15;
        return ((bits >>> 16) & 0x8000) | (exponent << 10) | ((bits >>> 13) & 0x3FF);
    }

    private static void putHalf(byte[] buf, int at, float value) {
        int bits = halfBits(value);
        buf[at] = (byte) bits;
        buf[at + 1] = (byte) (bits >>> 8);
    }

    private static void putFloat(byte[] buf, int at, float value) {
        int bits = Float.floatToIntBits(value);
        for (int i = 0; i < 4; i++) {
            buf[at + i] = (byte) (bits >>> (8 * i));
        }
    }

    // ─── Data and reference arithmetic ───────────────────────────────────────

    /** Multiples of 1/8 in [-2, 2]: exact in FLOAT, HALF, BFLOAT16 and DOUBLE. */
    private static double[] eighths(int count, Random rng) {
        double[] v = new double[count];
        for (int i = 0; i < count; i++) {
            v[i] = (rng.nextInt(33) - 16) / 8.0;
        }
        return v;
    }

    private static double[] trits(int count, Random rng) {
        double[] v = new double[count];
        for (int i = 0; i < count; i++) {
            v[i] = rng.nextInt(3) - 1;
        }
        return v;
    }

    private static INDArray tensor(double[] data, DataType type, long... shape) {
        return Nd4j.createFromArray(data).reshape(shape).castTo(type);
    }

    private static double[] values(INDArray array) {
        return array.castTo(DataType.DOUBLE).dup('c').reshape(array.length()).toDoubleVector();
    }

    /** {@code x [m,inner] @ y [inner,n]}: the sums, and the sums of absolute products, row-major. */
    private static double[][] product(double[] x, double[] y, int m, int inner, int n) {
        double[] sum = new double[m * n];
        double[] magnitude = new double[m * n];
        for (int r = 0; r < m; r++) {
            for (int c = 0; c < n; c++) {
                double s = 0;
                double mag = 0;
                for (int i = 0; i < inner; i++) {
                    double p = x[r * inner + i] * y[i * n + c];
                    s += p;
                    mag += Math.abs(p);
                }
                sum[r * n + c] = s;
                magnitude[r * n + c] = mag;
            }
        }
        return new double[][]{sum, magnitude};
    }

    private static double[] transpose(double[] x, int rows, int cols) {
        double[] t = new double[x.length];
        for (int r = 0; r < rows; r++) {
            for (int c = 0; c < cols; c++) {
                t[c * rows + r] = x[r * cols + c];
            }
        }
        return t;
    }

    private static double[] scaled(double[] x, double factor) {
        double[] s = new double[x.length];
        for (int i = 0; i < x.length; i++) {
            s[i] = x[i] * factor;
        }
        return s;
    }

    // ─── Tolerances ──────────────────────────────────────────────────────────

    /** Machine epsilon of a storage (the spacing of values at 1.0). */
    private static double epsilon(DataType type) {
        switch (type) {
            case DOUBLE:
                return 0x1.0p-52;
            case FLOAT:
                return 0x1.0p-23;
            case HALF:
                return 0x1.0p-10;
            case BFLOAT16:
                return 0x1.0p-7;
            default:
                throw new IllegalArgumentException("not a GGML output storage: " + type);
        }
    }

    /** Smallest HALF subnormal: the absolute rounding floor of a HALF result. */
    private static double floor(DataType type) {
        return type == DataType.HALF ? 0x1.0p-24 : 0.0;
    }

    /**
     * Relative error, against the sum of absolute products, of an accumulation in a storage: FLOAT64 and
     * FLOAT32 accumulate in themselves; HALF and BFLOAT16 may accumulate in their own storage.
     */
    private static double accumulationTolerance(DataType storage, int terms) {
        switch (storage) {
            case DOUBLE:
                return 1e-11;
            case FLOAT:
                return 3e-5;
            default:
                return (terms + 4) * epsilon(storage);
        }
    }

    // ─── Assertions ──────────────────────────────────────────────────────────

    private static void assertIdentical(double[] expected, double[] actual, String message) {
        assertEquals(expected.length, actual.length, message + ": length");
        for (int i = 0; i < expected.length; i++) {
            if (expected[i] != actual[i]) {
                fail(message + ": element " + i + " expected " + expected[i] + " but was " + actual[i]);
            }
        }
    }

    private static void assertClose(double[] expected, double[] actual, double[] tolerance, String message) {
        assertEquals(expected.length, actual.length, message + ": length");
        for (int i = 0; i < expected.length; i++) {
            if (!(Math.abs(expected[i] - actual[i]) <= tolerance[i])) {
                fail(message + ": element " + i + " expected " + expected[i] + " but was " + actual[i]
                        + " (tolerance " + tolerance[i] + ")");
            }
        }
    }
}
