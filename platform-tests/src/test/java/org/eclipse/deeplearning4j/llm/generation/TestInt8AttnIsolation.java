package org.eclipse.deeplearning4j.llm.generation;

import lombok.extern.slf4j.Slf4j;
import org.junit.jupiter.api.Test;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.api.ops.impl.transforms.custom.KVCacheQuantize;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.indexing.NDArrayIndex;

import java.util.Arrays;
import java.util.List;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Tiny eager op-level isolation of the INT8-V2 quantised decode attention.
 * No model, no DSP, no pipeline — exercises dot_product_attention_v2's INT8 branch
 * directly (quantise-on-write + fused quantised read) and compares to the float path
 * on identical data. Splits kernel correctness from DSP capture/wiring.
 */
@Slf4j
public class TestInt8AttnIsolation {

    @Test
    public void testQuantisedDecodeAttnVsFloat() {
        Nd4j.getRandom().setSeed(42);
        final int B = 1, qH = 2, kvH = 2, hd = 8, S = 4; // cache length 4, GQA 1:1 here
        final int cachePosVal = S - 1;                    // write current token at last slot
        final double scaleFactor = 1.0 / Math.sqrt(hd);

        // Decode-step tensors: 1 query token, current K/V for that token, pre-filled cache.
        INDArray query      = Nd4j.rand(DataType.FLOAT, B, 1, qH, hd);
        INDArray keyCur     = Nd4j.rand(DataType.FLOAT, B, 1, kvH, hd);
        INDArray valCur     = Nd4j.rand(DataType.FLOAT, B, 1, kvH, hd);
        INDArray keyCacheF  = Nd4j.rand(DataType.FLOAT, B, S, kvH, hd);
        INDArray valCacheF  = Nd4j.rand(DataType.FLOAT, B, S, kvH, hd);
        INDArray cachePos   = Nd4j.scalar((long) cachePosVal).castTo(DataType.INT64);
        INDArray empty      = Nd4j.empty(DataType.FLOAT);

        // ── Float reference: op writes keyCur at cachePos then attends over the cache ──
        INDArray refOut = execDpaV2(query, valCur, keyCur, keyCacheF.dup(), valCacheF.dup(),
                cachePos, scaleFactor, null, null);
        log.info("[FLOAT] out[0,0,0,:]={}", Arrays.toString(sliceHead(refOut)));

        // ── Quantise the caches per (pos,head) row over headDim (matches read-kernel scale layout) ──
        int rows = B * S * kvH;
        INDArray[] kq = quantizeCache(keyCacheF, rows, hd, B, S, kvH);
        INDArray[] vq = quantizeCache(valCacheF, rows, hd, B, S, kvH);
        INDArray keyCacheI8 = kq[0], keyScale = kq[1];
        INDArray valCacheI8 = vq[0], valScale = vq[1];

        // ── Quantised path: INT8 caches + scale inputs 9/10 ──
        INDArray quantOut = execDpaV2(query, valCur, keyCur, keyCacheI8, valCacheI8,
                cachePos, scaleFactor, keyScale, valScale);
        log.info("[QUANT] out[0,0,0,:]={}", Arrays.toString(sliceHead(quantOut)));

        // ── Compare (INT8 tolerance) ──
        INDArray diff = refOut.sub(quantOut);
        double maxAbs = Nd4j.getExecutioner().execAndReturn(
                new org.nd4j.linalg.api.ops.impl.reduce.same.AMax(diff)).getFinalResult().doubleValue();
        double refMax = refOut.amaxNumber().doubleValue();
        double rel = refMax > 1e-9 ? maxAbs / refMax : maxAbs;
        log.info("[ISOLATION] maxAbsErr={} refMax={} relErr={}", maxAbs, refMax, rel);
        assertTrue(rel < 0.10,
                "Quantised decode attn vs float relErr " + rel + " (>10%). FLOAT=" +
                        Arrays.toString(sliceHead(refOut)) + " QUANT=" + Arrays.toString(sliceHead(quantOut)));
    }

    /**
     * ADR 0107 V2 ROW-INLINE variant: same comparison, but each INT8 cache row of the
     * [B,S,kvH,hd+4] tensor carries its own FLOAT32 scale in bytes [hd, hd+4), so there are no
     * scale inputs 9/10 — the layout GenerationPipeline feeds the frozen decode plan. Exercises
     * KVCacheQuantize inline mode, the row-inline write in kvInPlaceWriteQuantisedBSHD and the
     * row-inline read in fusedGQADecodeQuantisedCuda/Cpu.
     */
    @Test
    public void testQuantisedDecodeAttnInlineScaleVsFloat() {
        Nd4j.getRandom().setSeed(42);
        final int B = 1, qH = 2, kvH = 2, hd = 8, S = 4;
        final int cachePosVal = S - 1;
        final double scaleFactor = 1.0 / Math.sqrt(hd);

        INDArray query      = Nd4j.rand(DataType.FLOAT, B, 1, qH, hd);
        INDArray keyCur     = Nd4j.rand(DataType.FLOAT, B, 1, kvH, hd);
        INDArray valCur     = Nd4j.rand(DataType.FLOAT, B, 1, kvH, hd);
        INDArray keyCacheF  = Nd4j.rand(DataType.FLOAT, B, S, kvH, hd);
        INDArray valCacheF  = Nd4j.rand(DataType.FLOAT, B, S, kvH, hd);
        INDArray cachePos   = Nd4j.scalar((long) cachePosVal).castTo(DataType.INT64);

        // Float reference
        INDArray refOut = execDpaV2(query, valCur, keyCur, keyCacheF.dup(), valCacheF.dup(),
                cachePos, scaleFactor, null, null);
        log.info("[FLOAT-inline] out[0,0,0,:]={}", Arrays.toString(sliceHead(refOut)));

        // Row-inline quantize (each row = hd INT8 values ++ that row's f32 scale) — pipeline recipe.
        INDArray keyCacheI8 = quantizeCacheInline(keyCacheF, B, S, kvH, hd);
        INDArray valCacheI8 = quantizeCacheInline(valCacheF, B, S, kvH, hd);

        // Quantised path with NO scale inputs — the op reads each row's scale from the row itself.
        INDArray quantOut = execDpaV2(query, valCur, keyCur, keyCacheI8, valCacheI8,
                cachePos, scaleFactor, null, null);
        log.info("[QUANT-inline] out[0,0,0,:]={}", Arrays.toString(sliceHead(quantOut)));

        INDArray diff = refOut.sub(quantOut);
        double maxAbs = Nd4j.getExecutioner().execAndReturn(
                new org.nd4j.linalg.api.ops.impl.reduce.same.AMax(diff)).getFinalResult().doubleValue();
        double refMax = refOut.amaxNumber().doubleValue();
        double rel = refMax > 1e-9 ? maxAbs / refMax : maxAbs;
        log.info("[ISOLATION-inline] maxAbsErr={} refMax={} relErr={}", maxAbs, refMax, rel);
        assertTrue(rel < 0.10,
                "INLINE quantised decode attn vs float relErr " + rel + " (>10%). FLOAT=" +
                        Arrays.toString(sliceHead(refOut)) + " QUANT=" + Arrays.toString(sliceHead(quantOut)));
    }

    /**
     * Model-geometry variant: GQA 8:2, headDim 256, cache 26 with only the prefix filled —
     * exactly the failing pipeline's shapes. Catches GQA head-mapping or masked-tail bugs the
     * 1:1 small case cannot.
     */
    @Test
    public void testQuantisedDecodeAttnInlineScaleModelGeometry() {
        Nd4j.getRandom().setSeed(42);
        final int B = 1, qH = 8, kvH = 2, hd = 256, S = 26, filled = 16;
        final int cachePosVal = filled; // decode writes the current token at position 16
        final double scaleFactor = 1.0 / Math.sqrt(hd);

        INDArray query  = Nd4j.rand(DataType.FLOAT, B, 1, qH, hd).subi(0.5).muli(4.0);
        INDArray keyCur = Nd4j.rand(DataType.FLOAT, B, 1, kvH, hd).subi(0.5).muli(4.0);
        INDArray valCur = Nd4j.rand(DataType.FLOAT, B, 1, kvH, hd).subi(0.5).muli(4.0);
        // Cache: prefix [0,filled) random (prefill), rest zeros (padding) — pipeline layout.
        INDArray keyCacheF = Nd4j.zeros(DataType.FLOAT, B, S, kvH, hd);
        INDArray valCacheF = Nd4j.zeros(DataType.FLOAT, B, S, kvH, hd);
        keyCacheF.get(org.nd4j.linalg.indexing.NDArrayIndex.all(),
                org.nd4j.linalg.indexing.NDArrayIndex.interval(0, filled),
                org.nd4j.linalg.indexing.NDArrayIndex.all(), org.nd4j.linalg.indexing.NDArrayIndex.all())
                .assign(Nd4j.rand(DataType.FLOAT, B, filled, kvH, hd).subi(0.5).muli(4.0));
        valCacheF.get(org.nd4j.linalg.indexing.NDArrayIndex.all(),
                org.nd4j.linalg.indexing.NDArrayIndex.interval(0, filled),
                org.nd4j.linalg.indexing.NDArrayIndex.all(), org.nd4j.linalg.indexing.NDArrayIndex.all())
                .assign(Nd4j.rand(DataType.FLOAT, B, filled, kvH, hd).subi(0.5).muli(4.0));
        INDArray cachePos = Nd4j.scalar((long) cachePosVal).castTo(DataType.INT64);
        // Decode mask [1,1,1,S]: positions [0,filled] visible (0), tail masked (-1e9).
        INDArray mask = Nd4j.zeros(DataType.FLOAT, 1, 1, 1, S);
        for (int p = filled + 1; p < S; p++) mask.putScalar(0, 0, 0, p, -1e9f);

        INDArray[] ref = execDpaV2WithBias(query, valCur, keyCur, keyCacheF.dup(), valCacheF.dup(),
                cachePos, scaleFactor, mask);
        INDArray keyCacheI8 = quantizeCacheInline(keyCacheF, B, S, kvH, hd);
        INDArray valCacheI8 = quantizeCacheInline(valCacheF, B, S, kvH, hd);
        INDArray[] quant = execDpaV2WithBias(query, valCur, keyCur, keyCacheI8, valCacheI8,
                cachePos, scaleFactor, mask);
        INDArray refOut = ref[0], quantOut = quant[0];

        INDArray diff = refOut.sub(quantOut);
        double maxAbs = Nd4j.getExecutioner().execAndReturn(
                new org.nd4j.linalg.api.ops.impl.reduce.same.AMax(diff)).getFinalResult().doubleValue();
        double refMax = refOut.amaxNumber().doubleValue();
        double rel = refMax > 1e-9 ? maxAbs / refMax : maxAbs;
        log.info("[ISOLATION-geom] maxAbsErr={} refMax={} relErr={}", maxAbs, refMax, rel);
        assertTrue(rel < 0.10,
                "Model-geometry (GQA 8:2 hd=256) inline quantised attn vs float relErr " + rel
                        + " (>10%). FLOAT=" + Arrays.toString(sliceHead(refOut))
                        + " QUANT=" + Arrays.toString(sliceHead(quantOut)));

        assertScoresAndLogitsMatch(ref, quant, qH, S, filled + 1);
    }

    // Outputs 1/2 (scores, logits) are [1, qH, 1, S]. Rows [0, attended) are the written, unmasked
    // prefix. Past it the float path stores the bias-shifted logit and the INT8 path the masked
    // one, so only prefix logits are compared; every INT8 score there must be exactly zero.
    private void assertScoresAndLogitsMatch(INDArray[] ref, INDArray[] quant, int qH, int S, int attended) {
        float[] refScores = ref[1].dup().data().asFloat();
        float[] quantScores = quant[1].dup().data().asFloat();
        float[] refLogits = ref[2].dup().data().asFloat();
        float[] quantLogits = quant[2].dup().data().asFloat();
        double maxScoreErr = 0, maxLogitErr = 0, maxLogit = 0;
        for (int h = 0; h < qH; h++) {
            double scoreSum = 0;
            for (int p = 0; p < S; p++) {
                int i = h * S + p;
                scoreSum += quantScores[i];
                maxScoreErr = Math.max(maxScoreErr, Math.abs(refScores[i] - quantScores[i]));
                if (p < attended) {
                    maxLogitErr = Math.max(maxLogitErr, Math.abs(refLogits[i] - quantLogits[i]));
                    maxLogit = Math.max(maxLogit, Math.abs(refLogits[i]));
                } else {
                    assertEquals(0f, quantScores[i], "INT8 score of masked row " + p + ", head " + h);
                }
            }
            assertEquals(1.0, scoreSum, 1e-4, "INT8 scores of head " + h + " must sum to 1");
        }
        log.info("[ISOLATION-geom] maxScoreErr={} maxLogitErr={} maxLogit={}", maxScoreErr, maxLogitErr, maxLogit);
        assertTrue(maxScoreErr < 0.05, "INT8 vs float attention scores maxAbsErr " + maxScoreErr);
        assertTrue(maxLogitErr < 0.05 * maxLogit,
                "INT8 vs float attention logits maxAbsErr " + maxLogitErr + " (max |logit| " + maxLogit + ")");
    }

    // ─────────────────────────────────────────────────────────────────────────────
    // INT8 in-place route with query mask, value mask and training dropout
    // ─────────────────────────────────────────────────────────────────────────────
    //
    // Contract: with INT8 caches the op equals the FLOAT in-place route run on the DEQUANTIZED caches
    // (the current window rows come from the float window in both): value mask = keys excluded with
    // -inf (weight 0, a fully masked row gives zero weights and a zero output, never NaN), query
    // mask multiplies the output as Keras does (output = (Pd V) * qMask[..., None]; the returned
    // weights stay unmasked), training dropout p gives a binary keep mask M (output 3) with
    // returned weights P * M / (1 - p) and output = those weights times the attended values.

    private static final int MB = 2, MQH = 4, MKVH = 2, MHD = 8, MS = 6, MPOS = MS - 1;
    private static final double MSCALE = 1.0 / Math.sqrt(MHD);
    private static final double MASKED_TOLERANCE = 1e-4;

    /** Query mask, value mask, both, and a fully masked batch on both INT8 layouts. */
    @Test
    public void testQuantisedDecodeMasksMatchFloatOnDequantizedCache() {
        for (boolean inline : new boolean[]{false, true}) {
            MaskedFixture f = new MaskedFixture(inline, 4242L);
            String layout = inline ? "row-inline" : "separate-scale";
            INDArray qMask = Nd4j.ones(DataType.FLOAT, MB, 1);
            qMask.putScalar(new long[]{1, 0}, 0.0);
            INDArray vMask = keyKeep(new int[][]{{1, 3}, {0}});
            INDArray fullyMasked = keyKeep(new int[][]{{2}, {0, 1, 2, 3, 4, 5}});
            INDArray[][] cases = {{qMask, null}, {null, vMask}, {qMask, vMask}, {null, fullyMasked}};
            String[] names = {"query mask", "value mask", "query + value mask", "fully masked batch"};
            for (int c = 0; c < cases.length; c++) {
                String label = layout + " " + names[c];
                INDArray[] quant = f.execQuant(cases[c][0], cases[c][1], 0.0, false);
                INDArray[] ref = f.execFloat(cases[c][0], cases[c][1], 0.0, false);
                assertEquals(3, quant.length, label + " output count");
                assertNoNaN(quant, label);
                assertMaxAbs(ref[0], quant[0], MASKED_TOLERANCE, label + " output");
                assertMaxAbs(ref[1], quant[1], MASKED_TOLERANCE, label + " weights");
                assertFiniteLogits(ref[2], quant[2], label);
            }
            INDArray[] quant = f.execQuant(null, fullyMasked, 0.0, false);
            assertAllZero(quant[0].get(NDArrayIndex.point(1)), layout + " fully masked batch output");
            assertAllZero(quant[1].get(NDArrayIndex.point(1)), layout + " fully masked batch weights");
            INDArray[] qMasked = f.execQuant(qMask, null, 0.0, false);
            assertAllZero(qMasked[0].get(NDArrayIndex.point(1)), layout + " query-masked output");
        }
    }

    /**
     * Training dropout (with and without a value mask) on both INT8 layouts: binary keep mask, kept
     * weights = the float route's undropped weights / (1 - p), dropped weights 0, logits untouched,
     * output = returned weights times (dequantized V with the current row from the window). p = 1
     * drops everything without NaN.
     */
    @Test
    public void testQuantisedDecodeTrainingDropoutMatchesContract() {
        final double p = 0.25;
        for (boolean inline : new boolean[]{false, true}) {
            MaskedFixture f = new MaskedFixture(inline, 777L);
            for (INDArray vMask : new INDArray[]{null, keyKeep(new int[][]{{0, 4}, {2}})}) {
                String label = (inline ? "row-inline" : "separate-scale") + " dropout"
                        + (vMask == null ? "" : " + value mask");
                INDArray[] quant = f.execQuant(null, vMask, p, true);
                INDArray[] undropped = f.execFloat(null, vMask, 0.0, false);
                assertEquals(4, quant.length, label + " output count");
                assertNoNaN(quant, label);
                assertArrayEquals(quant[1].shape(), quant[3].shape(), label + " keep mask shape");
                float[] keep = quant[3].castTo(DataType.FLOAT).dup('c').data().asFloat();
                float[] weights = quant[1].castTo(DataType.FLOAT).dup('c').data().asFloat();
                float[] before = undropped[1].castTo(DataType.FLOAT).dup('c').data().asFloat();
                for (int i = 0; i < keep.length; i++) {
                    assertTrue(keep[i] == 0.0f || keep[i] == 1.0f, label + " keep mask must be binary at " + i);
                    double expected = keep[i] == 0.0f ? 0.0 : before[i] / (1.0 - p);
                    assertEquals(expected, weights[i], MASKED_TOLERANCE * Math.max(1.0, Math.abs(expected)),
                            label + " weight at " + i);
                }
                assertFiniteLogits(undropped[2], quant[2], label);
                assertMaxAbs(weightedValues(quant[1], f.attendedValues()), quant[0], MASKED_TOLERANCE,
                        label + " output equals the dropped weights times V");
            }
            INDArray[] allDropped = f.execQuant(null, null, 1.0, true);
            assertNoNaN(allDropped, "p=1");
            assertAllZero(allDropped[0], "p=1 output");
            assertAllZero(allDropped[1], "p=1 weights");
            assertAllZero(allDropped[3], "p=1 keep mask");
        }
    }

    /** Float caches, their INT8 quantization (separate scales or row-inline) and the dequantized caches. */
    private final class MaskedFixture {
        final INDArray query, keyCur, valCur, keyCacheI8, valCacheI8, keyScale, valScale, keyDeq, valDeq;
        final INDArray cachePos = Nd4j.scalar((long) MPOS).castTo(DataType.INT64);

        MaskedFixture(boolean inline, long seed) {
            Nd4j.getRandom().setSeed(seed);
            query = Nd4j.rand(DataType.FLOAT, MB, 1, MQH, MHD).subi(0.5).muli(2.0);
            keyCur = Nd4j.rand(DataType.FLOAT, MB, 1, MKVH, MHD).subi(0.5).muli(2.0);
            valCur = Nd4j.rand(DataType.FLOAT, MB, 1, MKVH, MHD).subi(0.5).muli(2.0);
            INDArray keyCacheF = Nd4j.rand(DataType.FLOAT, MB, MS, MKVH, MHD).subi(0.5).muli(2.0);
            INDArray valCacheF = Nd4j.rand(DataType.FLOAT, MB, MS, MKVH, MHD).subi(0.5).muli(2.0);
            if (inline) {
                keyCacheI8 = quantizeCacheInline(keyCacheF, MB, MS, MKVH, MHD);
                valCacheI8 = quantizeCacheInline(valCacheF, MB, MS, MKVH, MHD);
                keyScale = null;
                valScale = null;
            } else {
                INDArray[] kq = quantizeCache(keyCacheF, MB * MS * MKVH, MHD, MB, MS, MKVH);
                INDArray[] vq = quantizeCache(valCacheF, MB * MS * MKVH, MHD, MB, MS, MKVH);
                keyCacheI8 = kq[0];
                keyScale = kq[1];
                valCacheI8 = vq[0];
                valScale = vq[1];
            }
            keyDeq = dequantize(keyCacheI8, keyScale);
            valDeq = dequantize(valCacheI8, valScale);
        }

        /** INT8 route on fresh copies of the caches (the op writes the current row in place). */
        INDArray[] execQuant(INDArray qMask, INDArray vMask, double p, boolean training) {
            INDArray empty = Nd4j.empty(DataType.FLOAT);
            DynamicCustomOp.DynamicCustomOpsBuilder b = DynamicCustomOp.builder("dot_product_attention_v2");
            INDArray qm = qMask == null ? empty : qMask;
            INDArray vm = vMask == null ? empty : vMask;
            if (keyScale != null) {
                b.addInputs(query, valCur, keyCur, qm, vm, keyCacheI8.dup(), valCacheI8.dup(), cachePos, empty,
                        keyScale.dup(), valScale.dup());
            } else {
                b.addInputs(query, valCur, keyCur, qm, vm, keyCacheI8.dup(), valCacheI8.dup(), cachePos, empty);
            }
            b.addFloatingPointArguments(MSCALE, p);
            b.addBooleanArguments(false, training, true);
            return Nd4j.exec(b.build());
        }

        /** FLOAT in-place route on the dequantized caches. */
        INDArray[] execFloat(INDArray qMask, INDArray vMask, double p, boolean training) {
            INDArray empty = Nd4j.empty(DataType.FLOAT);
            DynamicCustomOp op = DynamicCustomOp.builder("dot_product_attention_v2")
                    .addInputs(query, valCur, keyCur, qMask == null ? empty : qMask, vMask == null ? empty : vMask,
                            keyDeq.dup(), valDeq.dup(), cachePos, empty)
                    .addFloatingPointArguments(MSCALE, p)
                    .addBooleanArguments(false, training, true)
                    .build();
            return Nd4j.exec(op);
        }

        /** The values the decode attends: dequantized V with the current row taken from the window. */
        INDArray attendedValues() {
            INDArray values = valDeq.dup();
            values.get(NDArrayIndex.all(), NDArrayIndex.point(MPOS), NDArrayIndex.all(), NDArrayIndex.all())
                    .assign(valCur.get(NDArrayIndex.all(), NDArrayIndex.point(0), NDArrayIndex.all(),
                            NDArrayIndex.all()));
            return values;
        }
    }

    /**
     * INT8 [B, S, kvH, hd] times separate FLOAT32 scales [B, S, kvH], or row-inline [B, S, kvH, hd + 4]
     * whose last 4 bytes are the row's little-endian FLOAT32 scale (scales == null), to FLOAT.
     */
    private static INDArray dequantize(INDArray int8, INDArray scales) {
        int b = (int) int8.size(0), s = (int) int8.size(1), g = (int) int8.size(2);
        int hd = (int) (scales == null ? int8.size(3) - 4 : int8.size(3));
        INDArray out = Nd4j.create(DataType.FLOAT, b, s, g, hd);
        for (int bi = 0; bi < b; bi++) {
            for (int t = 0; t < s; t++) {
                for (int gi = 0; gi < g; gi++) {
                    float scale;
                    if (scales != null) {
                        scale = scales.getFloat(bi, t, gi);
                    } else {
                        int bits = 0;
                        for (int byteIndex = 0; byteIndex < 4; byteIndex++) {
                            int value = (int) int8.getDouble(bi, t, gi, hd + byteIndex);
                            bits |= (value & 0xff) << (8 * byteIndex);
                        }
                        scale = Float.intBitsToFloat(bits);
                    }
                    for (int d = 0; d < hd; d++) {
                        out.putScalar(new long[]{bi, t, gi, d}, int8.getDouble(bi, t, gi, d) * scale);
                    }
                }
            }
        }
        return out;
    }

    /** FLOAT [MB, MS] key keep mask: 1 except maskedKeys[b] in batch b. */
    private static INDArray keyKeep(int[][] maskedKeys) {
        INDArray mask = Nd4j.ones(DataType.FLOAT, MB, MS);
        for (int b = 0; b < maskedKeys.length; b++) {
            for (int t : maskedKeys[b]) mask.putScalar(new long[]{b, t}, 0.0);
        }
        return mask;
    }

    /** Weights [b, qH, 1, S] times BSHD values [b, S, kvH, hd] -> [b, 1, qH, hd] (GQA head mapping). */
    private static INDArray weightedValues(INDArray weights, INDArray values) {
        int batch = (int) weights.size(0), heads = (int) weights.size(1), seqKV = (int) weights.size(3);
        int kvHeads = (int) values.size(2), dim = (int) values.size(3);
        int headsPerKv = heads / kvHeads;
        INDArray out = Nd4j.create(DataType.DOUBLE, batch, 1, heads, dim);
        for (int b = 0; b < batch; b++) {
            for (int h = 0; h < heads; h++) {
                for (int d = 0; d < dim; d++) {
                    double acc = 0;
                    for (int t = 0; t < seqKV; t++) {
                        acc += weights.getDouble(b, h, 0, t) * values.getDouble(b, t, h / headsPerKv, d);
                    }
                    out.putScalar(new long[]{b, 0, h, d}, acc);
                }
            }
        }
        return out;
    }

    /** Logits agree wherever the float route's logit is finite (an excluded key is masked in both). */
    private static void assertFiniteLogits(INDArray expected, INDArray actual, String what) {
        assertArrayEquals(expected.shape(), actual.shape(), what + " logits shape");
        float[] e = expected.castTo(DataType.FLOAT).dup('c').data().asFloat();
        float[] a = actual.castTo(DataType.FLOAT).dup('c').data().asFloat();
        for (int i = 0; i < e.length; i++) {
            if (Float.isInfinite(e[i]) || Math.abs(e[i]) > 1e30f) {
                assertTrue(Float.isInfinite(a[i]) || a[i] < -1e30f,
                        what + " logit " + i + " is excluded in the float route but " + a[i] + " in INT8");
                continue;
            }
            assertEquals(e[i], a[i], MASKED_TOLERANCE * Math.max(1.0, Math.abs(e[i])), what + " logit at " + i);
        }
    }

    private static void assertMaxAbs(INDArray expected, INDArray actual, double tolerance, String what) {
        assertArrayEquals(expected.shape(), actual.shape(), what + " shape");
        double maxDiff = expected.castTo(DataType.DOUBLE).sub(actual.castTo(DataType.DOUBLE)).amaxNumber().doubleValue();
        assertTrue(maxDiff < tolerance, what + " differs by " + maxDiff);
    }

    private static void assertAllZero(INDArray array, String what) {
        double[] values = array.castTo(DataType.DOUBLE).dup('c').data().asDouble();
        for (int i = 0; i < values.length; i++) {
            assertTrue(values[i] == 0.0, what + " must be zero at flat index " + i + ", got " + values[i]);
        }
    }

    private static void assertNoNaN(INDArray[] outputs, String what) {
        for (int i = 0; i < outputs.length; i++) {
            assertFalse(outputs[i].isNaN().any(), what + ": output " + i + " contains NaN");
        }
    }

    private INDArray[] execDpaV2WithBias(INDArray query, INDArray values, INDArray keys,
                                       INDArray keyCache, INDArray valueCache, INDArray cachePos,
                                       double scaleFactor, INDArray bias) {
        INDArray empty = Nd4j.empty(DataType.FLOAT);
        DynamicCustomOp op = DynamicCustomOp.builder("dot_product_attention_v2")
                .addInputs(query, values, keys, empty, empty, keyCache, valueCache, cachePos, bias)
                .addFloatingPointArguments(scaleFactor, 0.0)
                .addBooleanArguments(false, false, true)
                .build();
        return Nd4j.exec(op);
    }

    // ROW-INLINE quantize: [B,S,kvH,hd] float → INT8 [B,S,kvH,hd+4], each row = hd values ++ that
    // row's float32 scale (inside the logical tensor). Mirrors GenerationPipeline STEP 2.
    private INDArray quantizeCacheInline(INDArray cacheF, int B, int S, int kvH, int hd) {
        INDArray rowInline = Nd4j.exec(new KVCacheQuantize(cacheF, KVCacheQuantize.FORMAT_INT8, true))[0];
        Nd4j.getExecutioner().commit();
        rowInline.syncToHost();
        return rowInline;
    }

    // Quantise a [B,S,kvH,hd] float cache into INT8 [B,S,kvH,hd] + scales [B,S,kvH].
    private INDArray[] quantizeCache(INDArray cacheF, int rows, int hd, int B, int S, int kvH) {
        INDArray flat = cacheF.reshape(rows, hd);
        KVCacheQuantize q = new KVCacheQuantize(flat, KVCacheQuantize.FORMAT_INT8);
        INDArray[] r = Nd4j.exec(q);
        INDArray i8   = r[0].reshape(B, S, kvH, hd);
        INDArray sc   = r[1].reshape(B, S, kvH);
        return new INDArray[]{i8, sc};
    }

    private INDArray execDpaV2(INDArray query, INDArray values, INDArray keys,
                               INDArray keyCache, INDArray valueCache, INDArray cachePos,
                               double scaleFactor, INDArray keyScale, INDArray valScale) {
        INDArray empty = Nd4j.empty(DataType.FLOAT);
        DynamicCustomOp.DynamicCustomOpsBuilder b = DynamicCustomOp.builder("dot_product_attention_v2");
        if (keyScale != null) {
            b.addInputs(query, values, keys, empty, empty, keyCache, valueCache, cachePos, empty, keyScale, valScale);
        } else {
            b.addInputs(query, values, keys, empty, empty, keyCache, valueCache, cachePos, empty);
        }
        b.addFloatingPointArguments(scaleFactor, 0.0);
        b.addBooleanArguments(false, false, true); // useCausalMask, training, useFlashAttention
        DynamicCustomOp op = b.build();
        return Nd4j.exec(op)[0];
    }

    private float[] sliceHead(INDArray out) {
        // out is [B,1,qH,hd] — return the first head's headDim row.
        INDArray flat = out.reshape(out.length());
        int n = (int) Math.min(8, out.length());
        float[] r = new float[n];
        for (int i = 0; i < n; i++) r[i] = flat.getFloat(i);
        return r;
    }
}
