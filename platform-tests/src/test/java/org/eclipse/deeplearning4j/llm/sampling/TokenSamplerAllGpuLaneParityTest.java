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
package org.eclipse.deeplearning4j.llm.sampling;

import org.eclipse.deeplearning4j.llm.generation.sampling.SampledTokenContract;
import org.eclipse.deeplearning4j.llm.generation.sampling.SamplerUtils;
import org.eclipse.deeplearning4j.nd4j.autodiff.samediff.DspPlanCompilation;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.execution.DspHandle;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.impl.transforms.custom.TokenSample;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.indexing.NDArrayIndex;

import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.Random;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Cross-backend (CUDA/Triton, Vulkan, CPU-control) parity gate for the
 * {@code token_sample} GPU lane. Every lane runs the one program,
 * {@code kernelspec::emitTokenSampleProgram}
 * ({@code libnd4j/include/graph/kernelspec/TokenPrograms.h}), over the
 * {@code kernelspec::TokenSamplerContract}: Triton through {@code TritonTokenProgram.inc},
 * Vulkan through {@code VulkanTokenSamplerProgram.inc}. NVRTC/PTX decline token rows.
 *
 * <p>This class targets specifically the gaps not already covered by
 * {@link GreedyTokenSampleContractTest} (host-side greedy/split-path parity),
 * {@code TokenMaskParityTest} (eager-vs-SameDiff mask parity across sampler filter ops),
 * {@code VulkanTokenSamplerParityTest} (exhaustive Vulkan-vs-CUDA raw-bit parity) and
 * {@code RandomFamilyRawBitParityTest#testGpuTokenSampler397ContractMatrix} (Triton-only
 * GPU contract matrix):
 * <ol>
 *   <li>GREEDY must never acquire or advance the shared context RNG -- a structural
 *       guarantee of the shared program ({@code emitTokenSampleProgram} states no draw
 *       and the lane leases no generator when {@code mode == GREEDY}),
 *       checked here as an observable {@code Nd4j.getRandom()} state invariant across a
 *       dtype x rank x seed-sign matrix.</li>
 *   <li>The SAMPLE RNG lease rule: a positive (explicit) seed needs no lease and is fully
 *       deterministic regardless of ambient RNG state; a non-positive (CONTEXT_ROOT) seed
 *       advances the shared generator exactly once per invocation and replays
 *       deterministically from an identical starting state.</li>
 *   <li>A dtype x rank(1/2/3) x mask correctness matrix for GREEDY against the host
 *       {@link SampledTokenContract#greedyArgmax} oracle.</li>
 *   <li>DSP lane pin/audit: the token_sample plan, proven to have actually EXECUTED its
 *       compiled lane (not merely warmed up, via {@link DspPlanCompilation}), replays
 *       correctly when re-invoked with changed logits and a changed mask.</li>
 * </ol>
 *
 * <pre>
 *   cd platform-tests &amp;&amp; /home/agibsonccc/dev-apps/mvn/bin/mvn test \
 *     -Dbackend.artifactId=nd4j-cuda-12.9 -Dtest=TokenSamplerAllGpuLaneParityTest \
 *     -Dnd4j.dsp.diagnostics=ALL -Dnd4j.dsp.diagnostics.level=full \
 *     2&gt;&amp;1 | tee /tmp/token-sampler-all-gpu-lane-parity.log
 * </pre>
 */
public class TokenSamplerAllGpuLaneParityTest {

    // ---------------------------------------------------------------- shared helpers

    private static INDArray randomLogits(long[] shape, DataType dtype, long seed) {
        Random rng = new Random(seed);
        int n = 1;
        for (long d : shape) {
            n *= (int) d;
        }
        float[] flat = new float[n];
        for (int i = 0; i < n; i++) {
            flat[i] = rng.nextFloat() * 20f - 10f;
        }
        if (shape.length == 1) {
            try (INDArray f32 = Nd4j.createFromArray(flat)) {
                return dtype == DataType.FLOAT ? f32.dup() : f32.castTo(dtype);
            }
        }
        try (INDArray f32 = Nd4j.create(flat, shape, DataType.FLOAT)) {
            return dtype == DataType.FLOAT ? f32.dup() : f32.castTo(dtype);
        }
    }

    /** Per-row host greedy oracle: rank 1 is treated as a single row of length V. */
    private static long[] hostGreedyRows(INDArray logits, DataType dt) {
        if (logits.rank() == 1) {
            return new long[]{SampledTokenContract.greedyArgmax(logits.toFloatVector(), dt)};
        }
        long batch = logits.size(0);
        long[] out = new long[(int) batch];
        for (int b = 0; b < batch; b++) {
            float[] row = logits.get(NDArrayIndex.point(b), NDArrayIndex.all()).toFloatVector();
            out[b] = SampledTokenContract.greedyArgmax(row, dt);
        }
        return out;
    }

    /** Same oracle, with every column the mask excludes patched to the dtype sentinel first --
     *  exactly the native contract ("a cleared token reads as the dtype mask sentinel inside the
     *  sampling kernel, so the pick equals sampling a masked copy"). */
    private static long[] hostGreedyRowsMasked(INDArray logits, DataType dt, int[] maskWords) {
        double sentinel = SampledTokenContract.maskSentinel(dt);
        boolean rank1 = logits.rank() == 1;
        long batch = rank1 ? 1 : logits.size(0);
        long[] out = new long[(int) batch];
        for (int b = 0; b < batch; b++) {
            float[] row = rank1 ? logits.toFloatVector()
                    : logits.get(NDArrayIndex.point(b), NDArrayIndex.all()).toFloatVector();
            for (int v = 0; v < row.length; v++) {
                if (!TokenSample.tokenMaskAllows(maskWords, v)) {
                    row[v] = (float) sentinel;
                }
            }
            out[b] = SampledTokenContract.greedyArgmax(row, dt);
        }
        return out;
    }

    // -------------------------------------------------- 1. GREEDY never touches the RNG

    static Stream<Arguments> greedyNoAdvanceCases() {
        List<Arguments> cases = new ArrayList<>();
        for (DataType dt : new DataType[]{DataType.HALF, DataType.BFLOAT16, DataType.FLOAT, DataType.DOUBLE}) {
            for (int rank : new int[]{1, 2}) {
                for (long seed : new long[]{0L, 11L, -11L}) {
                    cases.add(Arguments.of(dt, rank, seed));
                }
            }
        }
        return cases.stream();
    }

    @ParameterizedTest(name = "greedy never advances RNG dtype={0} rank={1} seed={2}")
    @MethodSource("greedyNoAdvanceCases")
    void testGreedyNeverAdvancesOrAcquiresRng(DataType dtype, int rank, long seed) {
        long vocab = 37;
        long[] shape = rank == 1 ? new long[]{vocab} : new long[]{3, vocab};
        String context = "GREEDY dtype=" + dtype + " rank=" + rank + " seed=" + seed;
        try (INDArray logits = randomLogits(shape, dtype, 1000 + seed + rank)) {
            Nd4j.getRandom().setSeed(4242);
            long rootBefore = Nd4j.getRandom().rootState();
            long nodeBefore = Nd4j.getRandom().nodeState();
            TokenSample op = new TokenSample(logits, 0.0, 0, 0.0, seed);
            try (INDArray out = Nd4j.exec(op)[0]) {
                assertEquals(rootBefore, Nd4j.getRandom().rootState(),
                        context + ": GREEDY must never acquire/advance the RNG root state");
                assertEquals(nodeBefore, Nd4j.getRandom().nodeState(),
                        context + ": GREEDY must never acquire/advance the RNG node state");
                assertArrayEquals(hostGreedyRows(logits, dtype), out.toLongVector(), context);
            }
        }
    }

    // -------------------------------------------------- 2. dtype x rank x mask matrix

    static Stream<Arguments> dtypeRankMaskCases() {
        List<Arguments> cases = new ArrayList<>();
        for (DataType dt : new DataType[]{DataType.HALF, DataType.BFLOAT16, DataType.FLOAT, DataType.DOUBLE}) {
            for (int rank : new int[]{1, 2, 3}) {
                cases.add(Arguments.of(dt, rank, false));
                if (rank != 3) {
                    cases.add(Arguments.of(dt, rank, true));
                }
            }
        }
        return cases.stream();
    }

    @ParameterizedTest(name = "greedy dtype/rank/mask matrix dtype={0} rank={1} masked={2}")
    @MethodSource("dtypeRankMaskCases")
    void testGreedyDtypeRankMaskMatrix(DataType dtype, int rank, boolean masked) {
        long vocab = 41, batch = 3, seqLen = 4;
        long[] shape = rank == 1 ? new long[]{vocab}
                : rank == 2 ? new long[]{batch, vocab}
                : new long[]{batch, seqLen, vocab};
        String context = "dtype=" + dtype + " rank=" + rank + " masked=" + masked;
        try (INDArray logits = randomLogits(shape, dtype, 5000 + rank * 97 + (masked ? 1 : 0))) {
            if (rank == 3) {
                // SamplerUtils resolves rank-3 [batch, seq, vocab] by taking the last position
                // per row, exactly like the native decode call site; cross-check that directly
                // against the same per-row oracle applied to the sliced [batch, vocab] view.
                INDArray lastPos = logits.get(NDArrayIndex.all(), NDArrayIndex.point(seqLen - 1), NDArrayIndex.all());
                long[] expected = hostGreedyRows(lastPos, dtype);
                long[] actual = SamplerUtils.greedyTokens(logits);
                assertArrayEquals(expected, actual, context);
                return;
            }
            if (!masked) {
                TokenSample op = new TokenSample(logits, 0.0, 0, 0.0, 0L);
                try (INDArray out = Nd4j.exec(op)[0]) {
                    assertArrayEquals(hostGreedyRows(logits, dtype), out.toLongVector(), context);
                }
                return;
            }
            // Disallow every even id: whichever row's unmasked argmax lands on an even id must
            // move, proving the mask (not coincidence) drives the pick.
            List<Integer> allowed = new ArrayList<>();
            for (int v = 1; v < vocab; v += 2) {
                allowed.add(v);
            }
            int[] maskWords = TokenSample.packTokenMask(vocab,
                    allowed.stream().mapToInt(Integer::intValue).toArray());
            long[] expected = hostGreedyRowsMasked(logits, dtype, maskWords);
            try (INDArray mask = Nd4j.createFromArray(maskWords)) {
                TokenSample op = new TokenSample(logits, 0.0, 0, 0.0, 0L).withTokenMask(mask);
                try (INDArray out = Nd4j.exec(op)[0]) {
                    long[] actual = out.toLongVector();
                    assertArrayEquals(expected, actual, context);
                    for (long token : actual) {
                        if (token < vocab) {
                            assertTrue(TokenSample.tokenMaskAllows(maskWords, (int) token),
                                    context + ": token " + token + " must be mask-allowed");
                        }
                    }
                }
            }
        }
    }

    // -------------------------------------------------- 3. explicit seed: no lease, deterministic

    @Test
    void testExplicitSeedNeverAcquiresLeaseAndIsFullyDeterministic() {
        long vocab = 29, batch = 2;
        long seed = 123456789L; // positive -> explicit seed fixes the draw, needs no lease
        try (INDArray logits = randomLogits(new long[]{batch, vocab}, DataType.FLOAT, 777)) {
            Nd4j.getRandom().setSeed(1);
            long root1 = Nd4j.getRandom().rootState();
            long node1 = Nd4j.getRandom().nodeState();
            long[] out1;
            try (INDArray out = Nd4j.exec(new TokenSample(logits, 0.9, 0, 0.0, seed))[0]) {
                out1 = out.toLongVector();
            }
            assertEquals(root1, Nd4j.getRandom().rootState(),
                    "an explicit positive seed must never acquire/advance the RNG root state");
            assertEquals(node1, Nd4j.getRandom().nodeState(),
                    "an explicit positive seed must never acquire/advance the RNG node state");

            // Move the ambient generator to a completely different state; the SAME explicit seed
            // must still reproduce the identical draw, because the seed -- not the context
            // generator -- fixes it.
            Nd4j.getRandom().setStates(root1 ^ 0x5DEECE66DL, node1 + 97531L);
            long[] out2;
            try (INDArray out = Nd4j.exec(new TokenSample(logits, 0.9, 0, 0.0, seed))[0]) {
                out2 = out.toLongVector();
            }
            assertArrayEquals(out1, out2, "a positive seed fixes the draw regardless of ambient RNG state");
        }
    }

    // -------------------------------------------------- 4. CONTEXT_ROOT seed: single deterministic step

    @Test
    void testContextRootSeedAdvancesRngOnceAndReplaysDeterministically() {
        long vocab = 31, batch = 2;
        long seed = 0L; // non-positive -> CONTEXT_ROOT source
        try (INDArray logits = randomLogits(new long[]{batch, vocab}, DataType.FLOAT, 888)) {
            Nd4j.getRandom().setSeed(99);
            long root0 = Nd4j.getRandom().rootState();
            long node0 = Nd4j.getRandom().nodeState();

            long[] out1;
            try (INDArray out = Nd4j.exec(new TokenSample(logits, 0.9, 0, 0.0, seed))[0]) {
                out1 = out.toLongVector();
            }
            long root1 = Nd4j.getRandom().rootState();
            long node1 = Nd4j.getRandom().nodeState();
            assertTrue(root1 != root0 || node1 != node0,
                    "CONTEXT_ROOT seed source must advance the shared RNG state for a SAMPLE draw");

            // Replay from the IDENTICAL starting state: a single deterministic context-root step
            // means both the draw and the resulting state must match exactly.
            Nd4j.getRandom().setStates(root0, node0);
            long[] out2;
            try (INDArray out = Nd4j.exec(new TokenSample(logits, 0.9, 0, 0.0, seed))[0]) {
                out2 = out.toLongVector();
            }
            assertArrayEquals(out1, out2, "resetting to the same starting RNG state must reproduce the same draw");
            assertEquals(root1, Nd4j.getRandom().rootState(),
                    "the single context-root step must land on the same resulting root state");
            assertEquals(node1, Nd4j.getRandom().nodeState(),
                    "the single context-root step must land on the same resulting node state");
        }
    }

    // -------------------------------------------------- 5. DSP lane pin/audit + replay with changed input+mask

    private static INDArray executeUntilCompiled(SameDiff sd, SDVariable out, Map<String, INDArray> placeholders,
                                                  String context) {
        sd.outputSingle(placeholders, out.name());
        DspHandle handle = sd.dsp();
        DspPlanCompilation.requireCompiled(handle, context);
        return DspPlanCompilation.executeUntilLaneExecuted(handle,
                () -> sd.outputSingle(placeholders, out.name()), context);
    }

    private static Stream<DataType> rowProgramReplayDtypes() {
        return Stream.of(DataType.FLOAT, DataType.HALF);
    }

    @ParameterizedTest(name = "row-contract replay {0}")
    @MethodSource("rowProgramReplayDtypes")
    void testDspLaneReplaysWithChangedInputAndMaskAfterProvenCompiledExecution(DataType dtype) {
        long vocab = 23, batch = 2;
        int w = TokenSample.tokenMaskWords(vocab);
        try (SameDiff sd = SameDiff.create()) {
            SDVariable logitsVar = sd.placeHolder("logits", dtype, batch, vocab);
            SDVariable maskVar = sd.placeHolder("mask", DataType.INT32, w);
            SDVariable out = new TokenSample(sd, logitsVar, maskVar, 0.0, 0, 0.0, 0L).outputVariable();
            sd.setOutputs(out.name());
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);

            try (INDArray logits1 = randomLogits(new long[]{batch, vocab}, dtype, 321)) {
                int[] maskWords1 = TokenSample.packTokenMask(vocab, 1, 3, 5, 7, 9, 11, 13);
                try (INDArray mask1 = Nd4j.createFromArray(maskWords1)) {
                    Map<String, INDArray> inputs1 = Map.of("logits", logits1, "mask", mask1);
                    String context = "token_sample DSP lane on " + DspPlanCompilation.backendName();

                    long[] result1 = executeUntilCompiled(sd, out, inputs1, context + " warm-up").toLongVector();
                    assertArrayEquals(hostGreedyRowsMasked(logits1, dtype, maskWords1), result1,
                            context + ": first compiled-lane execution");

                    try (INDArray logits2 = randomLogits(new long[]{batch, vocab}, dtype, 654)) {
                        int[] maskWords2 = TokenSample.packTokenMask(vocab, 0, 2, 4, 6, 8, 10, 12);
                        try (INDArray mask2 = Nd4j.createFromArray(maskWords2)) {
                            Map<String, INDArray> inputs2 = Map.of("logits", logits2, "mask", mask2);
                            DspHandle handle = sd.dsp();
                            long[] result2 = DspPlanCompilation.executeUntilLaneExecuted(handle,
                                    () -> sd.outputSingle(inputs2, out.name()),
                                    context + " replay with changed input+mask").toLongVector();
                            assertArrayEquals(hostGreedyRowsMasked(logits2, dtype, maskWords2), result2,
                                    context + ": replay must read the NEW input and mask, not stale buffers");
                        }
                    }
                }
            }
        }
    }
}
