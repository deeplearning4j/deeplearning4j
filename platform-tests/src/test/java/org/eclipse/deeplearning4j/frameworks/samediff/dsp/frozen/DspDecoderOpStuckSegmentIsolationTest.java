/*
 *  ******************************************************************************
 *  *
 *  * This program and the accompanying materials are made available under the
 *  * terms of the Apache License, Version 2.0 which is available at
 *  * https://www.apache.org/licenses/LICENSE-2.0.
 *  *
 *  * SPDX-License-Identifier: Apache-2.0
 *  *****************************************************************************
 */
package org.eclipse.deeplearning4j.frameworks.samediff.dsp.frozen;

import lombok.extern.slf4j.Slf4j;
import org.eclipse.deeplearning4j.model.benchmark.BenchmarkConfig;
import org.eclipse.deeplearning4j.model.benchmark.BenchmarkConfigApplier;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.EnumSource;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.execution.DspDebugger;
import org.nd4j.autodiff.samediff.execution.PlanPhase;
import org.nd4j.common.tests.tags.NativeTag;
import org.nd4j.common.tests.tags.TagNames;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.impl.transforms.custom.FusedRoPE;
import org.nd4j.linalg.api.ops.impl.transforms.custom.OnnxMultiHeadAttention;
import org.nd4j.linalg.api.ops.impl.transforms.custom.SkipRmsNorm;
import org.nd4j.linalg.api.ops.impl.transforms.custom.SwishMul;
import org.nd4j.linalg.factory.Nd4j;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.Random;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Which decoder op leaves a frozen-plan segment stuck in warmup?
 *
 * <p>The SmolDocling decoder under OPTIMAL ends decode with about one segment per layer stuck
 * in warmup (30 of 696). Its op mix per layer is matmul, skip_rms_norm, fused_rope fed by
 * gathered cos/sin, reshapes whose target shape is built from shape_of/gather/stack, the
 * seven-input onnx_multi_head_attention writing a KV cache in place, and swish_mul. Each case
 * here adds one of those ops to a small single-token decode graph (SmolDocling sizes: hidden
 * 576, 9 heads, 3 KV heads, head dim 64) run under exactly the OPTIMAL settings, so the case
 * that reports stuck segments names the op. FULL_LAYER combines them in two layers.</p>
 *
 * <p>Seconds per case; no model is loaded. Inputs keep fixed shapes and fixed buffers so the
 * plan freezes and replays, as in decode.</p>
 */
@Slf4j
@NativeTag
@Tag(TagNames.SAMEDIFF)
@DisplayName("DSP decoder ops vs segments stuck in warmup")
public class DspDecoderOpStuckSegmentIsolationTest {

    private static final int HEADS = 9;
    private static final int KV_HEADS = 3;
    private static final int HEAD_DIM = 64;
    private static final int HIDDEN = HEADS * HEAD_DIM;
    private static final int KV_HIDDEN = KV_HEADS * HEAD_DIM;
    private static final int FFN = 1536;
    private static final int CACHE = 32;
    private static final int STEPS = 12;

    enum Case { SWISH_MUL, SKIP_RMS_NORM, FUSED_ROPE, DYN_RESHAPE, MHA_KV, FULL_LAYER }

    /** Fixed-buffer feeds, rewritten in place every step like decode does. */
    private static final class Feeds {
        final Map<String, INDArray> map = new HashMap<>();
        final List<Runnable> perStep = new ArrayList<>();
        int step;
    }

    @ParameterizedTest(name = "{0}")
    @EnumSource(Case.class)
    public void testNoSegmentStuckInWarmup(Case c) {
        BenchmarkConfig config = BenchmarkConfig.optimal();
        BenchmarkConfigApplier.apply(config);

        Feeds feeds = new Feeds();
        SameDiff sd = SameDiff.create();
        try {
            build(sd, c, feeds);
            BenchmarkConfigApplier.compileModel(sd, c.name(), List.of("out"), config);
            for (int step = 0; step < STEPS; step++) {
                feeds.step = step;
                feeds.perStep.forEach(Runnable::run);
                sd.output(feeds.map, "out").get("out");
            }

            DspDebugger debugger = DspDebugger.attach(sd);
            DspDebugger.GraphReplayReport replay = debugger.analyzeGraphReplay();
            DspDebugger.PlanReport plan = debugger.analyzePlan();
            assertNull(replay.errorMessage, c + ": replay report: " + replay.errorMessage);
            assertNull(plan.errorMessage, c + ": plan report: " + plan.errorMessage);

            List<String> stuck = new ArrayList<>();
            for (DspDebugger.SegmentReplayInfo s : replay.getStuckSegments()) {
                stuck.add(describe(plan, s));
            }
            List<String> failed = new ArrayList<>();
            for (DspDebugger.SegmentReplayInfo s : replay.getCaptureFailures()) {
                failed.add(describe(plan, s));
            }
            log.info("STUCK_ISOLATION case={} phase={} segments={} replaying={} stuck={} captureFailures={}",
                    c, replay.planPhase, replay.numSegments, replay.getReplayingSegments().size(),
                    stuck.size(), failed.size());
            stuck.forEach(s -> log.info("STUCK_ISOLATION case={} STUCK {}", c, s));
            failed.forEach(s -> log.info("STUCK_ISOLATION case={} CAPTURE_FAILED {}", c, s));

            assertEquals(PlanPhase.REPLAYING, replay.planPhase, c + ": plan never reached replay");
            assertTrue(stuck.isEmpty(), c + ": segments stuck in warmup: " + stuck);
            assertTrue(failed.isEmpty(), c + ": capture failures: " + failed);
        } finally {
            sd.close();
            feeds.map.values().forEach(INDArray::close);
        }
    }

    /** Segment index, its slot range and the ops in it. */
    private static String describe(DspDebugger.PlanReport plan, DspDebugger.SegmentReplayInfo s) {
        StringBuilder sb = new StringBuilder(s.toString());
        if (s.index >= 0 && s.index < plan.segments.size()) {
            DspDebugger.SegmentReport seg = plan.segments.get(s.index);
            sb.append(" slots[").append(seg.startSlot).append('-').append(seg.endSlot).append("] ops=");
            List<String> ops = new ArrayList<>();
            for (DspDebugger.SlotInfo slot : plan.slots) {
                if (slot.index >= seg.startSlot && slot.index <= seg.endSlot) {
                    ops.add(slot.opName + (slot.isRisky() ? "(" + slot.formatFlags() + ")" : ""));
                }
            }
            sb.append(ops);
        }
        return sb.toString();
    }

    // ─── Graphs ─────────────────────────────────────────────────────────────

    private static void build(SameDiff sd, Case c, Feeds feeds) {
        Random rng = new Random(20261112L);
        SDVariable x = placeholder(sd, feeds, rng, "x", 1, HIDDEN);
        SDVariable out;
        switch (c) {
            case SWISH_MUL:
                out = mlp(sd, rng, "l0", x);
                break;
            case SKIP_RMS_NORM:
                out = skipNorm(sd, rng, "l0", x, placeholder(sd, feeds, rng, "skip", 1, HIDDEN));
                break;
            case FUSED_ROPE: {
                SDVariable pos = position(sd, feeds, false);
                SDVariable q = sd.mmul("q", x, weight(sd, rng, "wq", HIDDEN, HIDDEN));
                SDVariable heads = sd.reshape(q, 1, 1, HEADS, HEAD_DIM);
                out = sd.reshape(rope(sd, rng, "l0", heads, pos), 1, HIDDEN);
                break;
            }
            case DYN_RESHAPE: {
                SDVariable q = sd.mmul("q", x, weight(sd, rng, "wq", HIDDEN, HIDDEN));
                out = sd.reshape(dynamicHeads(sd, "l0", q, HEADS), 1, HIDDEN);
                break;
            }
            case MHA_KV: {
                SDVariable pos = position(sd, feeds, true);
                SDVariable mask = mask(sd, feeds);
                SDVariable q = sd.reshape(sd.mmul("q", x, weight(sd, rng, "wq", HIDDEN, HIDDEN)), 1, 1, HIDDEN);
                SDVariable k = sd.reshape(sd.mmul("k", x, weight(sd, rng, "wk", HIDDEN, KV_HIDDEN)), 1, 1, KV_HIDDEN);
                SDVariable v = sd.reshape(sd.mmul("v", x, weight(sd, rng, "wv", HIDDEN, KV_HIDDEN)), 1, 1, KV_HIDDEN);
                out = sd.reshape(attention(sd, feeds, "l0", q, k, v, mask, pos), 1, HIDDEN);
                break;
            }
            case FULL_LAYER: {
                SDVariable pos = position(sd, feeds, true);
                SDVariable mask = mask(sd, feeds);
                SDVariable h = x;
                for (int layer = 0; layer < 2; layer++) {
                    h = decoderLayer(sd, feeds, rng, "l" + layer, h, mask, pos);
                }
                out = h;
                break;
            }
            default:
                throw new IllegalArgumentException(c.name());
        }
        out.mul("out", 1.0);
        sd.setOutputs("out");
    }

    private static SDVariable decoderLayer(SameDiff sd, Feeds feeds, Random rng, String p,
                                           SDVariable h, SDVariable mask, SDVariable pos) {
        SDVariable n = skipNorm(sd, rng, p + "_in", h, h.mul(p + "_res0", 0.0));
        SDVariable q = sd.mmul(p + "_q", n, weight(sd, rng, p + "_wq", HIDDEN, HIDDEN));
        SDVariable k = sd.mmul(p + "_k", n, weight(sd, rng, p + "_wk", HIDDEN, KV_HIDDEN));
        SDVariable v = sd.mmul(p + "_v", n, weight(sd, rng, p + "_wv", HIDDEN, KV_HIDDEN));
        SDVariable qr = rope(sd, rng, p + "_q", dynamicHeads(sd, p + "_q", q, HEADS), pos);
        SDVariable kr = rope(sd, rng, p + "_k", dynamicHeads(sd, p + "_k", k, KV_HEADS), pos);
        SDVariable attn = attention(sd, feeds, p,
                sd.reshape(qr, 1, 1, HIDDEN), sd.reshape(kr, 1, 1, KV_HIDDEN),
                sd.reshape(v, 1, 1, KV_HIDDEN), mask, pos);
        SDVariable o = sd.mmul(p + "_o", sd.reshape(attn, 1, HIDDEN), weight(sd, rng, p + "_wo", HIDDEN, HIDDEN));
        SDVariable post = skipNorm(sd, rng, p + "_post", o, h);
        return mlp(sd, rng, p, post).add(p + "_res1", o).add(p + "_res2", h);
    }

    private static SDVariable mlp(SameDiff sd, Random rng, String p, SDVariable in) {
        SDVariable gate = sd.mmul(p + "_gate", in, weight(sd, rng, p + "_wg", HIDDEN, FFN));
        SDVariable up = sd.mmul(p + "_up", in, weight(sd, rng, p + "_wu", HIDDEN, FFN));
        SDVariable act = new SwishMul(sd, gate, up).outputVariable();
        return sd.mmul(p + "_down", act, weight(sd, rng, p + "_wd", FFN, HIDDEN));
    }

    private static SDVariable skipNorm(SameDiff sd, Random rng, String p, SDVariable in, SDVariable skip) {
        SDVariable gamma = sd.var(p + "_gamma", det(rng, 0.1f, 1.0f, HIDDEN));
        return new SkipRmsNorm(sd, in, skip, gamma, 1e-5).outputVariables()[0];
    }

    /** cos/sin gathered from rope tables at the step position, as the imported decoder does. */
    private static SDVariable rope(SameDiff sd, Random rng, String p, SDVariable heads, SDVariable pos) {
        SDVariable cosTable = sd.constant(p + "_cos", det(rng, 0.5f, 0.5f, CACHE, HEAD_DIM / 2));
        SDVariable sinTable = sd.constant(p + "_sin", det(rng, 0.5f, 0.0f, CACHE, HEAD_DIM / 2));
        SDVariable cos = sd.gather(p + "_cos_at", cosTable, pos, 0);
        SDVariable sin = sd.gather(p + "_sin_at", sinTable, pos, 0);
        return new FusedRoPE(sd, heads, cos, sin, FusedRoPE.ROPE_TYPE_STANDARD).outputVariable();
    }

    /** [1, n*HEAD_DIM] -> [b, 1, n, HEAD_DIM] with b read from shape_of at run time. */
    private static SDVariable dynamicHeads(SameDiff sd, String p, SDVariable in, int numHeads) {
        SDVariable batch = sd.gather(p + "_b", sd.shape(p + "_shape", in), sd.constant(p + "_i0", Nd4j.scalar(0L)), 0);
        SDVariable target = sd.stack(p + "_target", 0, batch,
                sd.constant(p + "_one", Nd4j.scalar(1L)),
                sd.constant(p + "_nh", Nd4j.scalar((long) numHeads)),
                sd.constant(p + "_hd", Nd4j.scalar((long) HEAD_DIM)));
        return sd.reshape(p + "_heads", in, target);
    }

    private static SDVariable attention(SameDiff sd, Feeds feeds, String p, SDVariable q, SDVariable k,
                                        SDVariable v, SDVariable mask, SDVariable pos) {
        long[] cacheShape = {1, KV_HEADS, CACHE, HEAD_DIM};
        SDVariable pastK = sd.placeHolder(p + "_past_key", DataType.FLOAT, cacheShape);
        SDVariable pastV = sd.placeHolder(p + "_past_value", DataType.FLOAT, cacheShape);
        feeds.map.put(pastK.name(), Nd4j.create(DataType.FLOAT, cacheShape));
        feeds.map.put(pastV.name(), Nd4j.create(DataType.FLOAT, cacheShape));
        return new OnnxMultiHeadAttention(sd, q, k, v, mask, pastK, pastV,
                sd.getVariable("cache_position"), HEADS, 0.0, false, 1).outputVariables()[0];
    }

    // ─── Feeds and constants ────────────────────────────────────────────────

    private static SDVariable placeholder(SameDiff sd, Feeds feeds, Random rng, String name, long... shape) {
        INDArray buffer = Nd4j.create(DataType.FLOAT, shape);
        feeds.map.put(name, buffer);
        long seed = rng.nextLong();
        feeds.perStep.add(() -> {
            try (INDArray values = det(new Random(seed + feeds.step), 1.0f, 0.0f, shape)) {
                buffer.assign(values);
            }
        });
        return sd.placeHolder(name, DataType.FLOAT, shape);
    }

    /**
     * position_ids [1, 1] for the rope gathers; with {@code withCachePosition}, also the
     * scalar cache_position the attention reads (declared only where an attention uses it).
     */
    private static SDVariable position(SameDiff sd, Feeds feeds, boolean withCachePosition) {
        INDArray ids = Nd4j.create(DataType.INT64, 1, 1);
        feeds.map.put("position_ids", ids);
        feeds.perStep.add(() -> ids.assign(feeds.step));
        if (withCachePosition) {
            INDArray cachePos = Nd4j.scalar(DataType.INT64, 0L);
            feeds.map.put("cache_position", cachePos);
            feeds.perStep.add(() -> cachePos.assign(feeds.step));
            sd.placeHolder("cache_position", DataType.INT64);
        }
        return sd.placeHolder("position_ids", DataType.INT64, 1, 1);
    }

    private static SDVariable mask(SameDiff sd, Feeds feeds) {
        INDArray mask = Nd4j.create(DataType.FLOAT, 1, 1, 1, CACHE);
        feeds.map.put("mask", mask);
        feeds.perStep.add(() -> {
            float[] values = new float[CACHE];
            Arrays.fill(values, feeds.step + 1, CACHE, -1.0e9f);
            try (INDArray row = Nd4j.createFromArray(values).reshape(1, 1, 1, CACHE)) {
                mask.assign(row);
            }
        });
        return sd.placeHolder("mask", DataType.FLOAT, 1, 1, 1, CACHE);
    }

    private static SDVariable weight(SameDiff sd, Random rng, String name, int rows, int cols) {
        return sd.var(name, det(rng, 0.03f, 0.0f, rows, cols));
    }

    private static INDArray det(Random rng, float scale, float offset, long... shape) {
        long n = 1;
        for (long d : shape) n *= d;
        float[] data = new float[(int) n];
        for (int i = 0; i < data.length; i++) data[i] = (float) rng.nextGaussian() * scale + offset;
        return Nd4j.createFromArray(data).reshape(shape);
    }
}
