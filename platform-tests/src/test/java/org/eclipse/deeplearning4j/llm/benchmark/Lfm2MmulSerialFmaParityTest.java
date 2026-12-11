/* SPDX-License-Identifier: Apache-2.0 */
package org.eclipse.deeplearning4j.llm.benchmark;

import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.common.tests.tags.NativeTag;
import org.nd4j.linalg.BaseNd4jTestWithBackends;
import org.nd4j.linalg.api.blas.params.MMulTranspose;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.impl.reduce.Mmul;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.factory.Nd4jBackend;
import org.nd4j.linalg.indexing.NDArrayIndex;

import java.util.LinkedHashSet;
import java.util.Map;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertSame;

/**
 * D6 (ADR-0135 Phase 0, LFM2 CUDA decode regression): deterministic op-level
 * CUDA-vs-independent-host-reference parity for the exact {@code Mmul.Arithmetic.SERIAL_FMA}
 * HALF-input/FLOAT-output contract that every dense GGUF linear layer in LFM2-350M-Extract
 * goes through ({@link org.nd4j.ggml.architecture.QuantizedLinear#fp32Mmul}, invoked from
 * {@code QuantizedLinear.matMul}/{@code matMulFloatOutput}).
 *
 * <p>Real production shapes, pulled directly from the LFM2-350M-Extract-F16.gguf header
 * (hidden=1024, feed_forward_length=4608, attention.head_count=16, head_count_kv=8,
 * headDim=64, vocab_size=65536) rather than invented dimensions:</p>
 * <ul>
 *   <li>shortconv.in_proj: K=1024, N=3072 (fused B/C/x gate projection)</li>
 *   <li>shortconv.out_proj / attn_q / attn_output: K=1024, N=1024</li>
 *   <li>attn_k / attn_v: K=1024, N=512 (GQA, 8 kv heads x 64 headDim)</li>
 *   <li>ffn_gate / ffn_up: K=1024, N=4608</li>
 *   <li>ffn_down: K=4608, N=1024</li>
 *   <li>lm_head (tied embedding): K=1024, N=65536</li>
 * </ul>
 *
 * <p>Both the real prefill row count observed in D1/D4 logs (M=66, "Caenorhabditis elegans"
 * prompt) and the decode row count (M=1) are covered.</p>
 *
 * <p><b>Why the permuted-view B operand matters:</b> {@code QuantizedLinear.matMul} never
 * passes a {@code transposeB} flag. It calls {@code weightVar.permute(1, 0)} on the dense
 * {@code [N,K]} GGUF weight (producing a {@code [K,N]} view with swapped/F-ordered strides)
 * and feeds that view into {@code Mmul} with {@code MMulTranspose.allFalse()}. This is a
 * different code path from an explicit {@code transposeB=true} flag (already covered
 * generically by {@code TestReproducibleMmul}): the kernel must derive the access pattern
 * purely from the view's own shape/strides, not from an iArg. {@link #productionWeightViewParity}
 * therefore runs the SAME logical matmul two ways &mdash; a directly-allocated contiguous
 * {@code [K,N]} B and a permuted view of a {@code [N,K]} B &mdash; against the same independent
 * oracle, so a mismatch isolates whether the bug is in the kernel's math or specifically in its
 * handling of a permuted/non-contiguous operand (AGENTS.md: "Never use ews() as proof of
 * contiguity ... General paths must map logical coordinates through each operand's own shape
 * and strides").</p>
 *
 * <p>The activation operand is always read from an offset view of a larger owner buffer
 * (never the base pointer), matching how decode-time activations are slices of larger
 * fixed buffers.</p>
 *
 * <p>Oracle: ordered FLOAT-accumulated FMA over the HALF-decoded operands (the same
 * accumulation contract {@code QuantizedLinear.fp32Mmul} documents: HALF compute dtype +
 * FLOAT accumulation), not a native matmul of any kind, and not a DOUBLE-accumulated dot
 * product (which would silently paper over a FLOAT-accumulator-specific bug).</p>
 *
 * <p>Must load {@code libnd4j-math-kernels} before touching {@code MmulHelper.cu} based on
 * what this test finds.</p>
 */
@NativeTag
public class Lfm2MmulSerialFmaParityTest extends BaseNd4jTestWithBackends {

    @Override
    public char ordering() {
        return 'c';
    }

    private static final int PREFILL_M = 66; // observed D1/D4 log: "Prefill logits shape: [1, 66, 65536]"
    private static final int DECODE_M = 1;

    /** label, K, N -- taken directly from the GGUF header, see class javadoc. */
    public static Stream<Arguments> lfm2ShapeConfigs() {
        return configs().flatMap(backend -> Stream.of(
                Arguments.of(backend.get()[0], "shortconv.in_proj", 1024, 3072),
                Arguments.of(backend.get()[0], "shortconv.out_proj", 1024, 1024),
                Arguments.of(backend.get()[0], "attn_q", 1024, 1024),
                Arguments.of(backend.get()[0], "attn_kv (GQA, 8 kv heads)", 1024, 512),
                Arguments.of(backend.get()[0], "attn_output", 1024, 1024),
                Arguments.of(backend.get()[0], "ffn_gate_up", 1024, 4608),
                Arguments.of(backend.get()[0], "ffn_down", 4608, 1024),
                Arguments.of(backend.get()[0], "lm_head", 1024, 65536)
        ));
    }

    @ParameterizedTest(name = "{1} K={2} N={3} prefill M=66")
    @MethodSource("lfm2ShapeConfigs")
    public void productionWeightViewParityPrefill(Nd4jBackend backend, String label, int k, int n) {
        productionWeightViewParity(label, k, n, PREFILL_M);
    }

    @ParameterizedTest(name = "{1} K={2} N={3} decode M=1")
    @MethodSource("lfm2ShapeConfigs")
    public void productionWeightViewParityDecode(Nd4jBackend backend, String label, int k, int n) {
        productionWeightViewParity(label, k, n, DECODE_M);
    }

    /**
     * Runs the exact {@code SERIAL_FMA} HALF-in/FLOAT-out contract twice -- once with a
     * directly-allocated contiguous {@code [K,N]} weight and once with
     * {@code QuantizedLinear.matMul}'s real {@code denseWeight[N,K].permute(1,0)} view
     * pattern -- and checks both against the same independent oracle and against each other.
     */
    private void productionWeightViewParity(String label, int k, int n, int m) {
        int[] rows = representativeRows(m);
        int[] cols = representativeColumns(n);

        try (INDArray activationOwner = Nd4j.create(DataType.HALF, new long[]{m + 3, k + 8}, 'c');
             INDArray activation = activationOwner.get(
                     NDArrayIndex.interval(2, 2 + m), NDArrayIndex.interval(5, 5 + k));
             INDArray contiguousWeight = Nd4j.create(DataType.HALF, new long[]{k, n}, 'c');
             INDArray denseWeightNK = Nd4j.create(DataType.HALF, new long[]{n, k}, 'c');
             INDArray permutedWeight = denseWeightNK.permute(1, 0);
             INDArray contiguousOut = Nd4j.create(DataType.FLOAT, new long[]{m, n}, 'c');
             INDArray permutedOut = Nd4j.create(DataType.FLOAT, new long[]{m, n}, 'c')) {

            fillActivation(activation, 11);
            fillWeight(contiguousWeight, 5);
            // Fill denseWeightNK through the SAME logical [K,N] coordinates as contiguousWeight
            // (i.e. denseWeightNK[col][row] == contiguousWeight[row][col]) so both variants are
            // the exact same logical matrix and must produce bit-identical output.
            fillWeightTransposed(denseWeightNK, 5, k, n);

            Nd4j.exec(new Mmul(activation, contiguousWeight, contiguousOut, 1.0, 0.0,
                    MMulTranspose.allFalse(), Mmul.Arithmetic.SERIAL_FMA, DataType.FLOAT));
            Nd4j.exec(new Mmul(activation, permutedWeight, permutedOut, 1.0, 0.0,
                    MMulTranspose.allFalse(), Mmul.Arithmetic.SERIAL_FMA, DataType.FLOAT));

            for (int row : rows) {
                for (int col : cols) {
                    float expected = referenceDot(activation, contiguousWeight, row, col, k);
                    float contiguousActual = contiguousOut.getFloat(row, col);
                    float permutedActual = permutedOut.getFloat(row, col);
                    String context = label + " K=" + k + " N=" + n + " M=" + m + " row=" + row + " col=" + col;
                    assertEquals(Float.floatToIntBits(expected), Float.floatToIntBits(contiguousActual),
                            context + " contiguous-B vs oracle expected=" + expected + " actual=" + contiguousActual);
                    assertEquals(Float.floatToIntBits(expected), Float.floatToIntBits(permutedActual),
                            context + " permuted-view-B (the real QuantizedLinear.matMul pattern) vs oracle"
                                    + " expected=" + expected + " actual=" + permutedActual);
                    assertEquals(Float.floatToIntBits(contiguousActual), Float.floatToIntBits(permutedActual),
                            context + " contiguous-B and permuted-view-B must be bit-identical for the same"
                                    + " logical matrix (a mismatch here means the bug is in stride/view handling,"
                                    + " not in the FMA math itself)");
                }
            }
        }
    }

    /**
     * D6 cast-cache ABA case: the SAME backing buffer (not a new array), content mutated
     * in place between two DSP-compiled/replayed executions. {@code MmulHelper.cu}'s
     * {@code castWithPersistentCache} keys reuse of the cached FLOAT upcast of a
     * constant-flagged HALF weight on a generation/write-tick version, not merely pointer
     * identity. If that version check is broken, the second result will silently reflect
     * the FIRST (stale) weight contents instead of the freshly-assigned ones.
     */
    @ParameterizedTest(name = "cast-cache ABA {0}")
    @MethodSource("configs")
    public void castCacheReflectsContentChangeNotJustPointerIdentity(Nd4jBackend backend) {
        final int k = 1024, n = 1024, m = 1; // attn_output / shortconv.out_proj decode shape
        try (SameDiff sd = SameDiff.create();
             INDArray input = Nd4j.create(DataType.HALF, m, k)) {
            fillActivation(input, 11);

            INDArray denseWeightNK = Nd4j.create(DataType.HALF, new long[]{n, k}, 'c');
            fillWeightTransposed(denseWeightNK, 5, k, n);
            // GGUF-imported weights are marked constant at the buffer level regardless of
            // sd.var()/sd.constant() (observed directly in GenerationPipeline close() logs:
            // "data.isConstant=true" for sd.var()-registered weights); replicate that so this
            // test actually exercises the constant-keyed cache path instead of skipping it.
            denseWeightNK.data().setConstant(true);

            SDVariable activation = sd.placeHolder("activation", DataType.HALF, -1, k);
            SDVariable weight = sd.var("attn_output.weight", denseWeightNK);
            SDVariable weightView = weight.permute(1, 0);
            Mmul op = new Mmul(sd, activation, weightView, MMulTranspose.allFalse(),
                    Mmul.Arithmetic.SERIAL_FMA, DataType.FLOAT);
            op.outputVariable().rename("out");
            sd.setOutputs("out");
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);

            // Warm up, freeze, and replay a few times on the ORIGINAL contents.
            for (int iter = 0; iter < 3; iter++) {
                INDArray out = sd.output(Map.of("activation", input), "out").get("out");
                assertMatchesOracle(denseWeightNK, input, out, k, n,
                        "warmup iter=" + iter + " (original weight contents)");
            }

            // ABA: same object / same backing buffer, new contents.
            INDArray backing = sd.getVariable("attn_output.weight").getArr();
            assertSame(denseWeightNK, backing, "weight buffer identity must be unchanged for a true ABA case");
            fillWeightTransposed(backing, 9, k, n); // different salt -> different values, same address

            INDArray outAfterChange = sd.output(Map.of("activation", input), "out").get("out");
            assertMatchesOracle(backing, input, outAfterChange, k, n,
                    "post-content-change replay must reflect NEW weight contents, not a stale cached cast");

            // One more replay on the changed contents: confirm it is stable, not oscillating
            // between stale/fresh (which would indicate a racy or partially-invalidated cache).
            INDArray outStillChanged = sd.output(Map.of("activation", input), "out").get("out");
            assertMatchesOracle(backing, input, outStillChanged, k, n,
                    "second replay after content change must still reflect NEW weight contents");
        }
    }

    private static void assertMatchesOracle(INDArray denseWeightNK, INDArray activation, INDArray out,
                                              int k, int n, String context) {
        try (INDArray weightView = denseWeightNK.permute(1, 0)) {
            for (int row : representativeRows((int) activation.size(0))) {
                for (int col : representativeColumns(n)) {
                    float expected = referenceDot(activation, weightView, row, col, k);
                    float actual = out.getFloat(row, col);
                    assertEquals(Float.floatToIntBits(expected), Float.floatToIntBits(actual),
                            context + " row=" + row + " col=" + col + " expected=" + expected + " actual=" + actual);
                }
            }
        }
    }

    // ------------------------------------------------------------------
    // Independent host oracle: ordered FLOAT-accumulated FMA, HALF-decoded
    // operands. Deliberately NOT a native matmul of any kind and NOT
    // DOUBLE-accumulated (that would hide a FLOAT-accumulator-specific bug).
    // ------------------------------------------------------------------

    private static float referenceDot(INDArray a, INDArray b, long row, long col, long k) {
        float sum = 0.0f;
        for (long p = 0; p < k; p++) {
            float x = a.getFloat(row, p);
            float y = b.getFloat(p, col);
            sum = Math.fma(x, y, sum);
        }
        return sum;
    }

    private static int[] representativeRows(int m) {
        if (m <= 5) {
            int[] all = new int[m];
            for (int i = 0; i < m; i++) all[i] = i;
            return all;
        }
        LinkedHashSet<Integer> rows = new LinkedHashSet<>();
        rows.add(0); rows.add(1); rows.add(m / 2); rows.add(m - 2); rows.add(m - 1);
        return rows.stream().mapToInt(Integer::intValue).filter(r -> r >= 0 && r < m).distinct().sorted().toArray();
    }

    private static int[] representativeColumns(int n) {
        if (n <= 8) {
            int[] all = new int[n];
            for (int i = 0; i < n; i++) all[i] = i;
            return all;
        }
        LinkedHashSet<Integer> cols = new LinkedHashSet<>();
        cols.add(0); cols.add(1); cols.add(n / 2); cols.add(n / 2 + 37);
        cols.add(n - 2); cols.add(n - 1); cols.add(n / 3); cols.add(n * 7 / 11);
        return cols.stream().mapToInt(Integer::intValue).filter(c -> c >= 0 && c < n).distinct().sorted().toArray();
    }

    // Exactly representable in HALF (and FLOAT/BFLOAT16): no storage rounding ambiguity in the
    // fixture itself, so any observed mismatch is attributable to the kernel under test, not to
    // how the test's own fixture values round when stored. Pattern reused from the project's
    // existing proven SERIAL_FMA oracle fixtures (TestReproducibleMmul.fill()).
    private static final double[] EXACT_VALUES = {
            1.0078125, 0.9921875, -1, 0.00006103515625, 16, -16, .333984375
    };

    private static void fillActivation(INDArray a, int salt) {
        for (long i = 0; i < a.length(); i++) {
            a.putScalar(i, EXACT_VALUES[(int) ((i + salt) % EXACT_VALUES.length)]);
        }
    }

    private static void fillWeight(INDArray w, int salt) {
        for (long i = 0; i < w.length(); i++) {
            w.putScalar(i, EXACT_VALUES[(int) ((i + salt) % EXACT_VALUES.length)]);
        }
    }

    /** Fills an [N,K] array so that w[col][row] == the logical [K,N] fill pattern's [row][col]. */
    private static void fillWeightTransposed(INDArray denseWeightNK, int salt, int k, int n) {
        for (int col = 0; col < n; col++) {
            for (int row = 0; row < k; row++) {
                long logicalIndex = (long) row * n + col; // matches fillWeight's row-major [K,N] linear order
                denseWeightNK.putScalar(col, row, EXACT_VALUES[(int) ((logicalIndex + salt) % EXACT_VALUES.length)]);
            }
        }
    }

}
