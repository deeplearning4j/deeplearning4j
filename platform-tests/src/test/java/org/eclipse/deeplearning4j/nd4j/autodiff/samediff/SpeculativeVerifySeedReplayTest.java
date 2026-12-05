/*
 * This program and the accompanying materials are made available under the
 * terms of the Apache License, Version 2.0 which is available at
 * https://www.apache.org/licenses/LICENSE-2.0.
 * See the NOTICE file distributed with this work for additional information
 * regarding copyright ownership.
 * SPDX-License-Identifier: Apache-2.0
 */
package org.eclipse.deeplearning4j.nd4j.autodiff.samediff;

import java.util.Arrays;
import java.util.HashMap;
import java.util.HashSet;
import java.util.Map;
import java.util.Set;

import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.execution.DspHandle;
import org.nd4j.autodiff.samediff.internal.InferenceSession;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.impl.transforms.custom.SpeculativeVerify;
import org.nd4j.linalg.factory.Nd4j;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * speculative_verify under DSP capture and replay on CUDA re-draws for every new root seed. The seeded helper draws
 * its Philox uniforms inside the verify kernel from (rootSeed, rowBase), so a retained captured plan must carry each
 * frame's live rootSeed IArg into the replay: every frame runs as a replay of the same plan and equals eager
 * execution for its own seed, and the frames do not all give the same tokens. A seed frozen into the capture would
 * replay one token sequence for every seed and differ from eager.
 */
@Tag("dsp")
class SpeculativeVerifySeedReplayTest {
    private static final int K = 3;
    private static final int V = 7;
    private static final long ROW_BASE = SpeculativeVerify.DEFAULT_ROW_BASE;

    private static long seed(int frame) {
        // High bits significant: a narrowed or substituted seed cannot match eager.
        return (1L << 53) + 41 + 104729L * frame;
    }

    private static int replays(DspHandle handle) {
        int total = 0;
        for (int s = 0; s < handle.numSegments(); s++) {
            assertFalse(handle.isSegmentCaptureFailed(s), "capture failed for segment " + s);
            total += handle.segmentReplayCount(s);
        }
        return total;
    }

    private static void rebind(SpeculativeVerify op, long rootSeed) {
        op.clearIArguments();
        op.addIArgument(rootSeed, ROW_BASE);
    }

    @Test
    void everyReplayDrawsFromItsOwnRootSeed() {
        assumeTrue("cuda".equals(Nd4j.getBackend().getBackendId()), "runs in the nd4j-cuda-12.9 batch");
        assertTrue(Nd4j.getAffinityManager().getNumberOfDevices() > 0, "the nd4j-cuda batch has no CUDA device");
        final boolean previousDsp = InferenceSession.isDynamicShapePlanEnabled();
        // Uniform target rows: each draft is accepted with probability 1/V and the emitted token is drawn over the
        // residual, so the tokens depend on the uniforms, i.e. on the seed.
        try (SameDiff sd = SameDiff.create();
             INDArray target = Nd4j.valueArrayOf(new long[] {1, K + 1, V}, 1.0 / V, DataType.FLOAT);
             INDArray ids = Nd4j.createFromArray(1L, 2L, 3L)) {
            InferenceSession.setDynamicShapePlanEnabled(true);
            SDVariable t = sd.placeHolder("target", DataType.FLOAT, 1, K + 1, V);
            SDVariable d = sd.placeHolder("ids", DataType.INT64, K);
            SpeculativeVerify op = new SpeculativeVerify(sd, t.mul(1.0), d, seed(0), ROW_BASE);
            SDVariable[] outputs = op.outputVariables();
            String[] names = {outputs[0].name(), outputs[1].name()};
            sd.setOutputs(names);
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);
            Map<String, INDArray> feeds = new HashMap<>();
            feeds.put("target", target);
            feeds.put("ids", ids);

            // Warm until the plan is captured and replaying.
            sd.output(feeds, names);
            DspHandle handle = sd.dsp();
            assertTrue(handle.isCompiled(), "the native plan exists");
            for (int frame = 0; frame < 48 && replays(handle) < 2; frame++) sd.output(feeds, names);
            assertTrue(replays(handle) >= 2, "the plan never replayed: direct execution is no replay witness");
            long plan = handle.getNativePlanHandle().address();

            Set<String> distinct = new HashSet<>();
            for (int frame = 1; frame <= 8; frame++) {
                long rootSeed = seed(frame);
                rebind(op, rootSeed);
                INDArray[] expected = Nd4j.exec(new SpeculativeVerify(target, ids, rootSeed, ROW_BASE));
                int before = replays(sd.dsp());
                Map<String, INDArray> actual = sd.output(feeds, names);
                String what = "frame " + frame + ", rootSeed " + rootSeed;
                assertEquals(plan, sd.dsp().getNativePlanHandle().address(), what + ": a new seed must not replace the plan");
                assertTrue(replays(sd.dsp()) > before, what + ": the frame did not run as a replay of the captured plan");
                long[] tokens = actual.get(names[0]).dup('c').data().asLong();
                assertArrayEquals(expected[0].dup('c').data().asLong(), tokens, what + ": tokens vs eager");
                assertEquals(expected[1].getLong(0), actual.get(names[1]).getLong(0), what + ": accepted vs eager");
                distinct.add(Arrays.toString(tokens));
            }
            assertTrue(distinct.size() > 1,
                    "8 replays with 8 root seeds gave one token sequence " + distinct + ": the seed is frozen into the capture");
        } finally {
            InferenceSession.setDynamicShapePlanEnabled(previousDsp);
        }
    }
}
