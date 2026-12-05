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

package org.eclipse.deeplearning4j.nd4j.linalg.ops;

import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.common.tests.tags.NativeTag;
import org.nd4j.common.tests.tags.TagNames;
import org.nd4j.linalg.BaseNd4jTestWithBackends;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.factory.Nd4jBackend;

import java.util.Random;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Gates the flash-attention "with-scores" / "no-scores" numerical-parity fix in
 * {@code libnd4j/include/helpers/impl/FlashAttentionHelper.cpp} and
 * {@code libnd4j/include/helpers/cuda/FlashAttentionHelper.cu}: both the CUDA GQA kernel pair and the
 * CPU decode kernel accumulate in FP32 scratch ({@code FlashAccType<T>} on CUDA -- {@code float} for
 * every {@code T} except {@code double}; {@code HostAttentionAcc<T> = simdOps::AggregateType<T>::type}
 * on CPU) and round to the narrow output dtype exactly once, so a call that returns the attention
 * weights/logits and a call that returns neither must produce <b>bit-identical</b> output -- requesting
 * an auxiliary output must never perturb the main result.
 *
 * <h2>Mechanism: how a Java caller selects "with scores" vs "no scores"</h2>
 * {@code dot_product_attention_v2}'s output count is {@code block.outputWidth()} when positive, else a
 * shape-function default ({@code dot_product_attention_v2.cpp:392}: {@code numOutputs =
 * block.outputWidth() > 0 ? block.outputWidth() : (dropout > 0 ? 4 : 3)}). A {@link DynamicCustomOp}
 * built with one {@code addOutputs(...)} array computes only the attention output; one with three
 * (output, scores, logits) also computes the post-softmax weights and the pre-softmax (causal/mask
 * -excluded entries at {@code -inf}) logits. This directly controls {@code numOutputs} independently of
 * SameDiff/DSP graph-level dead-output elimination, which is what this test uses throughout.
 *
 * <h2>Which kernel pair this test gates, and which it deliberately does not</h2>
 * Reading {@code FlashAttentionHelper::forward4D} end to end shows the bit-identical contract is real
 * only for one specific pair of code paths, gated on grouped-query attention ({@code headsPerKvHead =
 * numHeads / numKvHeads > 1}, rank-4 BSHD queries/keys with {@code numHeads = queries.size(2) >
 * numKvHeads = keys.size(2)}):
 * <ul>
 *   <li><b>With scores/logits requested</b> ({@code FlashAttentionHelper.cpp:1592-1599}): {@code
 *       supportedType && validGqaLayout && headsPerKvHead > 1 && directAuxLayout && directBiasReadable}
 *       dispatches to {@code fusedGQAAttentionCudaWithScores} / {@code
 *       fusedGQAAttentionWithScores4DKernel}. That kernel's own logits-only sub-case carries an explicit
 *       production comment ({@code FlashAttentionHelper.cu} around lines 842-847, read earlier in this
 *       investigation) that it rebuilds each normalised probability with the same two roundings the
 *       scores row applies, in the same ascending kv order, specifically so the result is bit-identical
 *       to the scores row.</li>
 *   <li><b>Neither requested</b> ({@code FlashAttentionHelper.cpp:1606-1615}): {@code isDecode
 *       (seqLenQ==1) || directGqaRows (seqLenQ>1 && headsPerKvHead>1)} with {@code !needScores &&
 *       !needLogits} dispatches to {@code fusedGQADecodeCuda} / {@code fusedGQADecodeKernel} -- a
 *       separate kernel whose own comment states every score/output sum is "the same sequential chain
 *       over the same values" regardless of how many KV rows are staged through shared memory at once,
 *       i.e. independent of the {@code stageRows} shrink. That shrink (R) -- halving {@code stageRows}
 *       while {@code layoutBytes(stageRows) > GQA_DECODE_SHARED_LIMIT (48 * 1024)} -- sits under a
 *       fail-closed admission check (S): if even {@code stageRows == 1} still does not fit, the launcher
 *       calls {@code cudaFuncSetAttribute(..., cudaFuncAttributeMaxDynamicSharedMemorySize, smem)} and
 *       {@code THROW_EXCEPTION}s on failure rather than silently under-provisioning shared memory.
 *       Head dim 64/128/256 directly controls how hard this shrink has to work, so the admission-boundary
 *       methods below use headDim 64/128/256 specifically to cross it.</li>
 *   <li>On CPU, both calls run the identical {@code cpuDecode4D_} (reached through the {@code
 *       runHostRows} lambda, {@code FlashAttentionHelper.cpp:1457-1472}) for every shape this test uses
 *       outside of rank 3 and headDim==1 heads-per-kv; its own comment ({@code
 *       FlashAttentionHelper.cpp} around lines 300-301) states "context normalization must not depend on
 *       whether auxiliary outputs were requested" -- the scores/logits writes are pure side effects that
 *       never feed back into the P@V accumulation, so CPU bit-identity holds by construction.</li>
 * </ul>
 * <b>Deliberately out of scope for the bit-identical assertion:</b> plain (non-GQA, {@code
 * headsPerKvHead == 1}) multi-head and rank-3 attention. Reading the rest of {@code forward4D} shows the
 * no-aux route for that case is the permuted-buffer {@code fusedAttentionCuda} fast path ({@code
 * FlashAttentionHelper.cpp:1620-1758}, gated on {@code noGQA && !needScores && !needLogits}), while the
 * with-aux route for the very same shapes falls through every fast path (each requires either {@code
 * headsPerKvHead > 1} or {@code !needScores && !needLogits}) to the general cuBLAS-matmul + {@code
 * fusedCausalMaskSoftmaxCuda} fallback ({@code FlashAttentionHelper.cpp:1784-1929}) -- a genuinely
 * different kernel with a different reduction order, matching {@code
 * TestDotProductAttentionV2StridedViews}'s own treatment of rank 3 (both routes checked against a double
 * oracle with a 1e-4 relative tolerance, never against each other). Asserting bit-identity there would
 * not be testing a real production contract; this test does not do that. The rank-3 methods below check
 * every oracle/tolerance invariant a GQA case does, just not cross-call bit-identity.
 *
 * <h2>What every method asserts</h2>
 * <ol>
 *   <li>(GQA methods only) the attention output of a 3-output call ({@code addOutputs(out, scores,
 *       logits)}) is bit-identical (0 ULP, exact {@code double} equality after a lossless cast) to a
 *       1-output call ({@code addOutputs(out)}) on the same inputs.</li>
 *   <li>Both calls' output is within a small, dtype-scaled multiple of machine epsilon of a DOUBLE
 *       oracle computed in Java from the exact (dtype-rounded) inputs the op itself sees (a naive
 *       max-subtracted softmax over the same logits, in {@code double}). The tolerance is wide enough to
 *       tolerate the production kernels' different (numerically stabilized, power-of-two rescaled)
 *       reduction order against this test's plain sequential one, but far tighter than the magnitude a
 *       wrong-kernel-selection, shared-memory-corruption, or mixed-precision-accumulation bug would
 *       produce (an O(1) relative difference, not a few ULPs).</li>
 *   <li>When returned, the attention weights match the oracle's softmax weights exactly as described
 *       above (a fully excluded row/key has weight exactly 0, so this also implicitly checks causal and
 *       value-mask exclusion); the pre-softmax logits at every <em>kept</em> position match the oracle's
 *       {@code scale * sum_d Q K} value. Masked-position logits are intentionally not checked against a
 *       specific sentinel (only that they are very large and negative and that the corresponding weight
 *       is exactly 0) because the exact bit pattern the kernel writes there (true {@code -inf} vs. a
 *       large finite sentinel) was not directly confirmed while tracing this fix.</li>
 * </ol>
 * Dropout is always 0 ({@code training=false}, matching the task's requirement) and every input is a
 * fresh, contiguous ('c'-order) array -- strided/view coverage of this op already exists in {@code
 * TestDotProductAttentionV2StridedViews}; keeping inputs plain here keeps every GQA case on the "direct"
 * fast paths cited above rather than their broadcast/cast fallbacks.
 */
@NativeTag
@Tag(TagNames.CUSTOM_FUNCTIONALITY)
@DisplayName("Flash attention with-scores/no-scores numerical parity (FlashAttentionHelper forward4D)")
public class FlashAttentionScoresParityTest extends BaseNd4jTestWithBackends {

    /** Relative tolerance vs the DOUBLE oracle; matches the proven value in TestDotProductAttentionV2StridedViews. */
    private static final double FLOAT_ORACLE_TOL = 1e-4;
    /** ~6x HALF's relative machine epsilon (2^-10): one final rounding plus FP32-accumulation reduction-order slop. */
    private static final double HALF_ORACLE_TOL = 6e-3;
    /** ~4x BFLOAT16's relative machine epsilon (2^-7). */
    private static final double BF16_ORACLE_TOL = 3e-2;

    private static double oracleTol(DataType dtype) {
        if (dtype == DataType.HALF) return HALF_ORACLE_TOL;
        if (dtype == DataType.BFLOAT16) return BF16_ORACLE_TOL;
        return FLOAT_ORACLE_TOL;
    }

    // ─────────────────────────────────────────────────────────────────────────────
    // GQA rank 4 (headsPerKvHead = 2): bit-identical with-scores vs no-scores, plus oracle.
    // numQHeads=4, numKvHeads=2 throughout so every case below satisfies headsPerKvHead > 1,
    // the exact condition FlashAttentionHelper.cpp:1592 and :1607 both require.
    // ─────────────────────────────────────────────────────────────────────────────

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("GQA decode (seqQ=1,seqKV=1), HALF: with-scores vs no-scores bit-identical, both vs DOUBLE oracle")
    public void gqaDecodeTrivialHalf(Nd4jBackend backend) {
        runGqa(DataType.HALF, 2, 1, 1, 4, 2, 64, false, 1001L, "gqaDecodeTrivialHalf");
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("GQA decode (seqQ=1,seqKV=1), BFLOAT16: with-scores vs no-scores bit-identical, both vs DOUBLE oracle")
    public void gqaDecodeTrivialBfloat16(Nd4jBackend backend) {
        runGqa(DataType.BFLOAT16, 2, 1, 1, 4, 2, 64, false, 1002L, "gqaDecodeTrivialBfloat16");
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("GQA decode (seqQ=1,seqKV=1), FLOAT control: with-scores vs no-scores bit-identical, both vs DOUBLE oracle")
    public void gqaDecodeTrivialFloatControl(Nd4jBackend backend) {
        runGqa(DataType.FLOAT, 2, 1, 1, 4, 2, 64, false, 1003L, "gqaDecodeTrivialFloatControl");
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("GQA decode, odd seqKV=37, HALF")
    public void gqaDecodeOddKvHalf(Nd4jBackend backend) {
        runGqa(DataType.HALF, 2, 1, 37, 4, 2, 64, false, 1004L, "gqaDecodeOddKvHalf");
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("GQA decode, odd seqKV=37, BFLOAT16")
    public void gqaDecodeOddKvBfloat16(Nd4jBackend backend) {
        runGqa(DataType.BFLOAT16, 2, 1, 37, 4, 2, 64, false, 1005L, "gqaDecodeOddKvBfloat16");
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("GQA decode, long seqKV=160 (>128), causal, HALF")
    public void gqaDecodeLongKvCausalHalf(Nd4jBackend backend) {
        runGqa(DataType.HALF, 2, 1, 160, 4, 2, 64, true, 1006L, "gqaDecodeLongKvCausalHalf");
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("GQA decode, long seqKV=160 (>128), causal, BFLOAT16")
    public void gqaDecodeLongKvCausalBfloat16(Nd4jBackend backend) {
        runGqa(DataType.BFLOAT16, 2, 1, 160, 4, 2, 64, true, 1007L, "gqaDecodeLongKvCausalBfloat16");
    }

    // ─────────────────────────────────────────────────────────────────────────────
    // GQA fast-path accumulation order vs native, multi-tile cross-rescale. Every GQA
    // decode case above uses seqKV <= GQA_DECODE_TILE_SIZE_KV (256, FlashAttentionHelper.cu:57),
    // so fusedGQADecodeKernel's `for (kvStart = 0; kvStart < maxKV; kvStart += 256)` tile loop
    // (FlashAttentionHelper.cu:1363-1538) runs exactly once for every existing test -- the
    // running-max rescale of the accumulator (`tileRescale`, :1432-1452; the running-mean reweight
    // `tileOldWeight`, :1487-1537) has no prior coverage forcing a SECOND or THIRD tile to
    // actually execute against a non-trivial accumulated state. seqKV=517 here forces three
    // tiles (0-255, 256-511, 512-516) for every (batch, qHead) decode row, non-causal so every
    // row attends the full range and all three tiles always run. The oracle (`reference()`) is
    // tile-agnostic -- a single global max/sum pass over all seqKV -- so any cross-tile
    // rescale/reweight bug in the CUDA kernel shows up as an ordinary oracle-tolerance failure
    // here without the test needing to model tiling itself.
    // ─────────────────────────────────────────────────────────────────────────────

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("GQA decode, multi-tile cross-rescale seqKV=517 (3 tiles of 256), FLOAT32")
    public void gqaDecodeMultiTileCrossRescaleFloat32(Nd4jBackend backend) {
        runGqa(DataType.FLOAT, 2, 1, 517, 4, 2, 64, false, 6001L, "gqaDecodeMultiTileCrossRescaleFloat32");
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("GQA decode, multi-tile cross-rescale seqKV=517 (3 tiles of 256), HALF (deferred-reciprocal path)")
    public void gqaDecodeMultiTileCrossRescaleHalf(Nd4jBackend backend) {
        runGqa(DataType.HALF, 2, 1, 517, 4, 2, 64, false, 6002L, "gqaDecodeMultiTileCrossRescaleHalf");
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("GQA decode, multi-tile cross-rescale seqKV=517 (3 tiles of 256), BFLOAT16")
    public void gqaDecodeMultiTileCrossRescaleBfloat16(Nd4jBackend backend) {
        runGqa(DataType.BFLOAT16, 2, 1, 517, 4, 2, 64, false, 6003L, "gqaDecodeMultiTileCrossRescaleBfloat16");
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("GQA decode, multi-tile cross-rescale seqKV=517 (3 tiles of 256), causal, FLOAT32")
    public void gqaDecodeMultiTileCrossRescaleCausalFloat32(Nd4jBackend backend) {
        runGqa(DataType.FLOAT, 2, 1, 517, 4, 2, 64, true, 6004L, "gqaDecodeMultiTileCrossRescaleCausalFloat32");
    }

    // ─────────────────────────────────────────────────────────────────────────────
    // Forcing the cross-tile rescale deterministically: the seqKV=517 cases above use RANDOM Gaussian K, so a real cross-tile
    // rescale is only LIKELY, not GUARANTEED -- a kernel that silently skipped tileRescale /
    // tileOldWeight entirely could still land within oracleTol by chance on a given seed. These
    // variants force the rescale deterministically via runGqaTiledRescale (see its own doc).
    // ─────────────────────────────────────────────────────────────────────────────

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("GQA decode, deterministic 3-tile rescale (increasing max 0/+8/+16), FLOAT32")
    public void gqaDecodeTiledRescaleIncreasingFloat32(Nd4jBackend backend) {
        runGqaTiledRescale(DataType.FLOAT, true, false, 6101L, "gqaDecodeTiledRescaleIncreasingFloat32");
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("GQA decode, deterministic 3-tile rescale (increasing max 0/+8/+16), BFLOAT16")
    public void gqaDecodeTiledRescaleIncreasingBfloat16(Nd4jBackend backend) {
        runGqaTiledRescale(DataType.BFLOAT16, true, false, 6102L, "gqaDecodeTiledRescaleIncreasingBfloat16");
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("GQA decode, deterministic 3-tile rescale (increasing max 0/+8/+16), HALF (deferred-reciprocal path)")
    public void gqaDecodeTiledRescaleIncreasingHalf(Nd4jBackend backend) {
        runGqaTiledRescale(DataType.HALF, true, false, 6103L, "gqaDecodeTiledRescaleIncreasingHalf");
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("GQA decode, deterministic 3-tile rescale (increasing max 0/+8/+16), causal, FLOAT32")
    public void gqaDecodeTiledRescaleIncreasingCausalFloat32(Nd4jBackend backend) {
        runGqaTiledRescale(DataType.FLOAT, true, true, 6104L, "gqaDecodeTiledRescaleIncreasingCausalFloat32");
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("GQA decode, deterministic 3-tile rescale (decreasing max 16/+8/0, no-update branch), FLOAT32")
    public void gqaDecodeTiledRescaleDecreasingFloat32(Nd4jBackend backend) {
        runGqaTiledRescale(DataType.FLOAT, false, false, 6105L, "gqaDecodeTiledRescaleDecreasingFloat32");
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("GQA decode, deterministic 3-tile rescale (decreasing max 16/+8/0, no-update branch), BFLOAT16")
    public void gqaDecodeTiledRescaleDecreasingBfloat16(Nd4jBackend backend) {
        runGqaTiledRescale(DataType.BFLOAT16, false, false, 6106L, "gqaDecodeTiledRescaleDecreasingBfloat16");
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("GQA decode, deterministic 3-tile rescale (decreasing max 16/+8/0, no-update branch), HALF (deferred-reciprocal path)")
    public void gqaDecodeTiledRescaleDecreasingHalf(Nd4jBackend backend) {
        runGqaTiledRescale(DataType.HALF, false, false, 6107L, "gqaDecodeTiledRescaleDecreasingHalf");
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("GQA decode, deterministic 3-tile rescale (decreasing max 16/+8/0, no-update branch), causal, FLOAT32")
    public void gqaDecodeTiledRescaleDecreasingCausalFloat32(Nd4jBackend backend) {
        runGqaTiledRescale(DataType.FLOAT, false, true, 6108L, "gqaDecodeTiledRescaleDecreasingCausalFloat32");
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("GQA multi-row prefill, odd seqQ=seqKV=37, HALF")
    public void gqaPrefillOddSeqHalf(Nd4jBackend backend) {
        runGqa(DataType.HALF, 2, 37, 37, 4, 2, 64, false, 1008L, "gqaPrefillOddSeqHalf");
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("GQA multi-row prefill, odd seqQ=seqKV=37, BFLOAT16")
    public void gqaPrefillOddSeqBfloat16(Nd4jBackend backend) {
        runGqa(DataType.BFLOAT16, 2, 37, 37, 4, 2, 64, false, 1009L, "gqaPrefillOddSeqBfloat16");
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("GQA multi-row prefill, long seqQ=seqKV=160 (>128), causal, HALF")
    public void gqaPrefillLongSeqCausalHalf(Nd4jBackend backend) {
        runGqa(DataType.HALF, 2, 160, 160, 4, 2, 64, true, 1010L, "gqaPrefillLongSeqCausalHalf");
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("GQA multi-row prefill, long seqQ=seqKV=160 (>128), causal, FLOAT control")
    public void gqaPrefillLongSeqCausalFloatControl(Nd4jBackend backend) {
        runGqa(DataType.FLOAT, 2, 160, 160, 4, 2, 64, true, 1011L, "gqaPrefillLongSeqCausalFloatControl");
    }

    // ─────────────────────────────────────────────────────────────────────────────
    // Head-dim / shared-memory admission boundary (fusedGQADecodeLauncher's stageRows shrink
    // and the fail-closed cudaFuncSetAttribute admission check sitting above it). A GQA
    // multi-row shape (seqQ=5, headsPerKvHead=2) with a long seqKV forces several KV tiles
    // through shared memory at each of headDim 64/128/256.
    // ─────────────────────────────────────────────────────────────────────────────

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("Shared-memory admission boundary, headDim=64, HALF")
    public void gqaHeadDim64AdmissionHalf(Nd4jBackend backend) {
        runGqa(DataType.HALF, 1, 5, 200, 4, 2, 64, false, 2001L, "gqaHeadDim64AdmissionHalf");
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("Shared-memory admission boundary, headDim=128, HALF")
    public void gqaHeadDim128AdmissionHalf(Nd4jBackend backend) {
        runGqa(DataType.HALF, 1, 5, 200, 4, 2, 128, false, 2002L, "gqaHeadDim128AdmissionHalf");
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("Shared-memory admission boundary, headDim=256, BFLOAT16")
    public void gqaHeadDim256AdmissionBfloat16(Nd4jBackend backend) {
        runGqa(DataType.BFLOAT16, 1, 5, 256, 4, 2, 256, false, 2003L, "gqaHeadDim256AdmissionBfloat16");
    }

    // ─────────────────────────────────────────────────────────────────────────────
    // Value mask (forwardMaskedImpl -> keyMaskExclusionBias4D -> additive bias -> the same
    // forward4D dispatcher, since dropout=0 here): still a GQA shape, so still on the
    // bit-identical with-scores/no-scores pair above.
    // ─────────────────────────────────────────────────────────────────────────────

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("GQA with value mask, prefill seqQ=37 seqKV=53, HALF")
    public void gqaValueMaskPrefillHalf(Nd4jBackend backend) {
        runGqaMasked(DataType.HALF, 2, 37, 53, 4, 2, 64, false, 3001L, "gqaValueMaskPrefillHalf");
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("GQA with value mask, decode seqQ=1 seqKV=64, BFLOAT16")
    public void gqaValueMaskDecodeBfloat16(Nd4jBackend backend) {
        runGqaMasked(DataType.BFLOAT16, 2, 1, 64, 4, 2, 64, false, 3002L, "gqaValueMaskDecodeBfloat16");
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("GQA with value mask AND causal mask combined, seqQ=seqKV=37, HALF")
    public void gqaValueMaskCausalCombinedHalf(Nd4jBackend backend) {
        runGqaMasked(DataType.HALF, 2, 37, 37, 4, 2, 64, true, 3003L, "gqaValueMaskCausalCombinedHalf");
    }

    // ─────────────────────────────────────────────────────────────────────────────
    // Rank 3 (single effective head, numHeads=numKvHeads=1): NOT asserted bit-identical to
    // each other (see class javadoc) -- both routes are independently checked against the
    // DOUBLE oracle instead, exactly as the proven TestDotProductAttentionV2StridedViews does.
    // ─────────────────────────────────────────────────────────────────────────────

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("Rank 3, odd seqQ=29 seqKV=41, HALF: both routes vs DOUBLE oracle (no cross-call bit-identity claim)")
    public void rank3SingleHeadPrefillHalf(Nd4jBackend backend) {
        runRank3(DataType.HALF, 3, 29, 41, 64, false, 4001L, "rank3SingleHeadPrefillHalf");
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("Rank 3, decode seqQ=1 seqKV=130 (>128), causal, BFLOAT16")
    public void rank3SingleHeadDecodeBfloat16(Nd4jBackend backend) {
        runRank3(DataType.BFLOAT16, 2, 1, 130, 64, true, 4002L, "rank3SingleHeadDecodeBfloat16");
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("Rank 3, seqQ=seqKV=53, causal, FLOAT control")
    public void rank3SingleHeadFloatControl(Nd4jBackend backend) {
        runRank3(DataType.FLOAT, 2, 53, 53, 64, true, 4003L, "rank3SingleHeadFloatControl");
    }

    // ─────────────────────────────────────────────────────────────────────────────
    // Rank-3 BFLOAT16 fused-kernel admission (FlashAttentionHelper.cpp forward3D ~line 1167):
    // supportedType admits BFLOAT16 alongside HALF, so the no-scores/no-logits call below
    // dispatches to fusedAttentionCuda/fusedAttention3DKernel instead of the cuBLAS + fused
    // softmax fallback. fusedAttention3DLauncher is instantiated for every
    // SD_FLOAT_TYPES member (BUILD_SINGLE_TEMPLATE, FlashAttentionHelper.cu:1039) and the kernel
    // reads FlashNormalizeBeforePv<T>::value generically (FlashAttentionHelper.cu:380), so BF16
    // shares the same numeric code path as every other admitted type with nothing BF16-specific
    // to validate -- these methods pin that both the fast path (no-scores call) and the
    // fallback (with-scores call) agree with the oracle.
    // ─────────────────────────────────────────────────────────────────────────────

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("Rank 3, newly-admitted fused-kernel path, odd seqQ=seqKV=47, causal, BFLOAT16")
    public void rank3SingleHeadBfloat16FusedPathParity(Nd4jBackend backend) {
        runRank3(DataType.BFLOAT16, 2, 47, 47, 64, true, 4004L, "rank3SingleHeadBfloat16FusedPathParity");
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("Rank 3 raw-bit overflow boundary, newly-admitted fused-kernel path, BFLOAT16, vMagnitude=2.5e38 seqKV=2")
    public void rank3SingleHeadOverflowBoundaryBfloat16(Nd4jBackend backend) {
        runRank3Overflow(DataType.BFLOAT16, 2.5e38, 2, 5004L, "rank3SingleHeadOverflowBoundaryBfloat16");
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("Rank 3 raw-bit overflow boundary, FLOAT32 control, vMagnitude=2.5e38 seqKV=2")
    public void rank3SingleHeadOverflowBoundaryFloat32(Nd4jBackend backend) {
        runRank3Overflow(DataType.FLOAT, 2.5e38, 2, 5005L, "rank3SingleHeadOverflowBoundaryFloat32");
    }

    // ─────────────────────────────────────────────────────────────────────────────
    // Raw-bit online-vs-deferred-normalize overflow boundary. Gates FlashNormalizeBeforePv<T>
    // (FlashAttentionHelper.cu:108-115): default true (online normalize, rescale-as-you-go)
    // for every T except float16 (false -- deferred to one division at the very end, which is
    // only safe because its own storage max (65504) leaves enormous headroom under AccT=
    // float's range). All K rows within a (batch, kvHead) are set IDENTICAL, so every kv
    // position's raw logit ties exactly -- softmax weight is the exact uniform 1/seqKV,
    // independent of rounding. V rows are likewise identical at vMagnitude, so:
    //   - a correct, normalized accumulation reduces to exactly vMagnitude (weights sum to 1).
    //   - a buggy *unnormalized* accumulation (e.g. FlashNormalizeBeforePv regressed to "defer"
    //     for FLOAT32/BFLOAT16, whose own storage max sits right next to AccT=float's) sums
    //     seqKV * vMagnitude BEFORE any division -- deterministically exceeding dtype range.
    // FLOAT32/BFLOAT16 use vMagnitude=2.5e38 with seqKV=2 (2.5e38 is finite in both dtypes --
    // FLOAT32 max ~3.4028e38, BFLOAT16 max ~3.3895e38 -- but 2x it, 5.0e38, overflows both).
    // HALF is a control, not an overflow case: FlashNormalizeBeforePv<float16> is documented
    // "false" (deferred) and that is correct, so vMagnitude is pinned near HALF's own max
    // (65504) with seqKV=8 -- an unnormalized HALF-typed sum (240000) would itself overflow
    // HALF, yet the real accumulator is AccT=float, so the correct, expected result is still
    // exactly vMagnitude with no regression. One method call exercises both the "no aux"
    // decode/no-GQA-rows kernel (execOutputOnly -> fusedGQADecodeCuda /
    // fusedGQADecodeKernel, FlashAttentionHelper.cpp:1623-1630) and the "with scores" kernel
    // (execWithScores -> fusedGQAAttentionCudaWithScores / fusedGQAAttentionWithScores4DKernel,
    // :1606-1614) on the same inputs, same as every other GQA method in this file; the
    // existing @MethodSource("...#configs") parameterization already runs this against every
    // active backend (CPU native included, not just CUDA).
    // ─────────────────────────────────────────────────────────────────────────────

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("Raw-bit overflow boundary, GQA decode+scores, FLOAT32, vMagnitude=2.5e38 seqKV=2")
    public void gqaOverflowBoundaryFloat32(Nd4jBackend backend) {
        runGqaOverflow(DataType.FLOAT, 2.5e38, 2, 5001L, "gqaOverflowBoundaryFloat32");
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("Raw-bit overflow boundary, GQA decode+scores, BFLOAT16, vMagnitude=2.5e38 seqKV=2")
    public void gqaOverflowBoundaryBfloat16(Nd4jBackend backend) {
        runGqaOverflow(DataType.BFLOAT16, 2.5e38, 2, 5002L, "gqaOverflowBoundaryBfloat16");
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("Raw-bit overflow boundary control, GQA decode+scores, HALF, vMagnitude=30000 seqKV=8")
    public void gqaOverflowBoundaryHalfControl(Nd4jBackend backend) {
        runGqaOverflow(DataType.HALF, 30000.0, 8, 5003L, "gqaOverflowBoundaryHalfControl");
    }

    // ─────────────────────────────────────────────────────────────────────────────
    // Drivers
    // ─────────────────────────────────────────────────────────────────────────────

    /** GQA rank-4, no mask: asserts bit-identical with-scores vs no-scores, plus both vs the oracle. */
    private void runGqa(DataType dtype, int batch, int seqQ, int seqKV, int numHeads, int numKvHeads, int headDim,
                        boolean causal, long seed, String label) {
        runGqaInternal(dtype, batch, seqQ, seqKV, numHeads, numKvHeads, headDim, causal, false, seed, label, true);
    }

    /** GQA rank-4 with a value mask: still asserts bit-identical with-scores vs no-scores. */
    private void runGqaMasked(DataType dtype, int batch, int seqQ, int seqKV, int numHeads, int numKvHeads,
                              int headDim, boolean causal, long seed, String label) {
        runGqaInternal(dtype, batch, seqQ, seqKV, numHeads, numKvHeads, headDim, causal, true, seed, label, true);
    }

    /** Rank 3 (single effective head): oracle-only, no cross-call bit-identity assertion. */
    private void runRank3(DataType dtype, int batch, int seqQ, int seqKV, int headDim, boolean causal, long seed,
                          String label) {
        runGqaInternal(dtype, batch, seqQ, seqKV, 1, 1, headDim, causal, false, seed, label, false);
    }

    private void runGqaInternal(DataType dtype, int batch, int seqQ, int seqKV, int numHeads, int numKvHeads,
                                int headDim, boolean causal, boolean withMask, long seed, String label,
                                boolean rank4) {
        double scale = 1.0 / Math.sqrt(headDim);
        INDArray q, k, v;
        if (rank4) {
            q = roundTrip(randomDouble(seed, batch, seqQ, numHeads, headDim), dtype).castTo(dtype);
            k = roundTrip(randomDouble(seed + 1, batch, seqKV, numKvHeads, headDim), dtype).castTo(dtype);
            v = roundTrip(randomDouble(seed + 2, batch, seqKV, numKvHeads, headDim), dtype).castTo(dtype);
        } else {
            q = roundTrip(randomDouble(seed, batch, seqQ, headDim), dtype).castTo(dtype);
            k = roundTrip(randomDouble(seed + 1, batch, seqKV, headDim), dtype).castTo(dtype);
            v = roundTrip(randomDouble(seed + 2, batch, seqKV, headDim), dtype).castTo(dtype);
        }

        INDArray vMask = null;
        double[] maskBits = null;
        if (withMask) {
            Random mr = new Random(seed + 777);
            maskBits = new double[batch * seqKV];
            for (int i = 0; i < maskBits.length; i++) {
                maskBits[i] = mr.nextDouble() < 0.7 ? 1.0 : 0.0;
            }
            // Guarantee at least one kept key per batch row: an all-masked row is correctly
            // zero on every route and would hide the invariant under test, not strengthen it.
            for (int b = 0; b < batch; b++) {
                boolean anyKept = false;
                for (int j = 0; j < seqKV; j++) {
                    if (maskBits[b * seqKV + j] != 0.0) anyKept = true;
                }
                if (!anyKept) maskBits[b * seqKV] = 1.0;
            }
            INDArray maskDouble = Nd4j.createFromArray(maskBits).reshape('c', batch, seqKV);
            vMask = maskDouble.castTo(dtype);
        }

        int effectiveNumHeads = rank4 ? numHeads : 1;
        int effectiveNumKvHeads = rank4 ? numKvHeads : 1;
        double[] qFlat = flat(q), kFlat = flat(k), vFlat = flat(v);
        Reference ref = reference(qFlat, kFlat, vFlat, maskBits, batch, seqQ, seqKV, effectiveNumHeads,
                effectiveNumKvHeads, headDim, scale, causal);

        INDArray[] withScores = execWithScores(q, v, k, vMask, scale, causal);
        INDArray noScores = execOutputOnly(q, v, k, vMask, scale, causal);

        double tol = oracleTol(dtype);

        // (a) With-scores and no-scores output must be bit-identical -- the core fix under test.
        // Every rank4=true caller here (runGqa/runGqaMasked) uses numHeads=4, numKvHeads=2, i.e.
        // headsPerKvHead=2 > 1 -- the exact condition FlashAttentionHelper.cpp:1592 and :1607 both
        // require for the with-scores and no-aux dispatches to land on the bit-identical kernel pair
        // (see class javadoc). rank3=false callers (runRank3) never assert this.
        if (rank4) {
            assertBitIdentical(withScores[0], noScores, label + ": with-scores vs no-scores output (bit-identical)");
        }

        // (b) Both routes within tolerance of the DOUBLE oracle.
        assertClose(ref.out, withScores[0], tol, label + ": with-scores output vs oracle");
        assertClose(ref.out, noScores, tol, label + ": no-scores output vs oracle");

        // (c) Returned weights/logits match the oracle.
        assertClose(ref.weights, withScores[1], tol, label + ": weights vs oracle");
        assertLogitsMatch(ref, withScores[2], tol, label);
    }

    /**
     * Raw-bit online-normalize vs deferred-normalize overflow boundary (see the method-group comment
     * above). Fixed GQA decode shape (batch=1, seqQ=1, numHeads=4, numKvHeads=2, headDim=64 --
     * headsPerKvHead=2 &gt; 1 and isDecode -- the exact conditions FlashAttentionHelper.cpp:1606 and
     * :1623 both require), identical K rows per (batch, kvHead) across every seqKV position (exact
     * score ties, independent of Q), identical V rows at {@code vMagnitude}.
     */
    private void runGqaOverflow(DataType dtype, double vMagnitude, int seqKV, long seed, String label) {
        int batch = 1, seqQ = 1, numHeads = 4, numKvHeads = 2, headDim = 64;
        double scale = 1.0 / Math.sqrt(headDim);
        boolean causal = false;

        Random r = new Random(seed);
        double[] qFlat = new double[batch * seqQ * numHeads * headDim];
        for (int i = 0; i < qFlat.length; i++) qFlat[i] = (r.nextDouble() - 0.5) * 0.1;

        // One K row per (batch, kvHead), reused verbatim at every seqKV position below --
        // guarantees every kv position's raw logit ties exactly for a given query row.
        double[][] kRow = new double[batch * numKvHeads][headDim];
        for (double[] row : kRow) {
            for (int d = 0; d < headDim; d++) row[d] = (r.nextDouble() - 0.5) * 0.1;
        }
        double[] kFlat = new double[batch * seqKV * numKvHeads * headDim];
        double[] vFlat = new double[batch * seqKV * numKvHeads * headDim];
        for (int b = 0; b < batch; b++) {
            for (int j = 0; j < seqKV; j++) {
                for (int kv = 0; kv < numKvHeads; kv++) {
                    double[] row = kRow[b * numKvHeads + kv];
                    for (int d = 0; d < headDim; d++) {
                        int idx = ((b * seqKV + j) * numKvHeads + kv) * headDim + d;
                        kFlat[idx] = row[d];
                        vFlat[idx] = vMagnitude;
                    }
                }
            }
        }

        INDArray q = roundTrip(Nd4j.createFromArray(qFlat).reshape('c', (long) batch, seqQ, numHeads, headDim), dtype)
                .castTo(dtype);
        INDArray k = roundTrip(Nd4j.createFromArray(kFlat).reshape('c', (long) batch, seqKV, numKvHeads, headDim), dtype)
                .castTo(dtype);
        INDArray v = roundTrip(Nd4j.createFromArray(vFlat).reshape('c', (long) batch, seqKV, numKvHeads, headDim), dtype)
                .castTo(dtype);

        double[] qr = flat(q), kr = flat(k), vr = flat(v);
        Reference ref = reference(qr, kr, vr, null, batch, seqQ, seqKV, numHeads, numKvHeads, headDim, scale, causal);

        // Oracle sanity: the DOUBLE oracle normalizes before accumulating, so with every K row
        // (hence every weight) tied and every V row identical, it must reduce to exactly the
        // stored V value -- vMagnitude rounded to the storage dtype (2.5e38 is 2.4989e38 in
        // BFLOAT16 and inexact in FLOAT32), never the requested double. If this fails, the
        // test's own construction is broken, not the op under test.
        final double storedV = vr[0];
        for (double o : ref.out) {
            assertTrue(Double.isFinite(o), label + ": oracle itself is non-finite -- test construction bug");
            assertEquals(storedV, o, Math.max(1.0, Math.abs(storedV)) * 1e-9,
                    label + ": oracle (correctly normalized) should reduce tied identical-row V to vMagnitude");
        }

        INDArray[] withScores = execWithScores(q, v, k, null, scale, causal);
        INDArray noScores = execOutputOnly(q, v, k, null, scale, causal);

        assertBitIdentical(withScores[0], noScores, label + ": with-scores vs no-scores output (bit-identical)");

        double tol = oracleTol(dtype);
        for (Object[] route : new Object[][] {{"with-scores", withScores[0]}, {"no-scores", noScores}}) {
            String what = label + ": " + route[0];
            double[] got = flat((INDArray) route[1]);
            for (int i = 0; i < got.length; i++) {
                assertTrue(Double.isFinite(got[i]),
                        what + ": element " + i + " = " + got[i] + " (unnormalized/deferred P@V overflow -- "
                                + "FlashNormalizeBeforePv regression)");
            }
        }
        assertClose(ref.out, withScores[0], tol, label + ": with-scores output vs oracle");
        assertClose(ref.out, noScores, tol, label + ": no-scores output vs oracle");
        assertClose(ref.weights, withScores[1], tol, label + ": weights vs oracle");
        assertLogitsMatch(ref, withScores[2], tol, label);
    }

    /**
     * Rank-3 (single effective head) twin of {@link #runGqaOverflow}: no-scores dispatches to
     * forward3D's fused {@code fusedAttentionCuda} fast path (BF16-admitted, see the method
     * group comment above), with-scores dispatches to the cuBLAS + fused-softmax
     * fallback. Rank 3 is never asserted bit-identical between the two calls (see class
     * javadoc -- genuinely different kernels/reduction order), so each is checked independently
     * against the oracle, matching {@link #runRank3}'s own treatment.
     */
    private void runRank3Overflow(DataType dtype, double vMagnitude, int seqKV, long seed, String label) {
        int batch = 1, seqQ = 1, headDim = 64;
        double scale = 1.0 / Math.sqrt(headDim);
        boolean causal = false;

        Random r = new Random(seed);
        double[] qFlat = new double[batch * seqQ * headDim];
        for (int i = 0; i < qFlat.length; i++) qFlat[i] = (r.nextDouble() - 0.5) * 0.1;

        // One K row per batch, reused verbatim at every seqKV position -- guarantees every kv
        // position's raw logit ties exactly for a given query row.
        double[][] kRow = new double[batch][headDim];
        for (double[] row : kRow) {
            for (int d = 0; d < headDim; d++) row[d] = (r.nextDouble() - 0.5) * 0.1;
        }
        double[] kFlat = new double[batch * seqKV * headDim];
        double[] vFlat = new double[batch * seqKV * headDim];
        for (int b = 0; b < batch; b++) {
            for (int j = 0; j < seqKV; j++) {
                for (int d = 0; d < headDim; d++) {
                    int idx = (b * seqKV + j) * headDim + d;
                    kFlat[idx] = kRow[b][d];
                    vFlat[idx] = vMagnitude;
                }
            }
        }

        INDArray q = roundTrip(Nd4j.createFromArray(qFlat).reshape('c', (long) batch, seqQ, headDim), dtype)
                .castTo(dtype);
        INDArray k = roundTrip(Nd4j.createFromArray(kFlat).reshape('c', (long) batch, seqKV, headDim), dtype)
                .castTo(dtype);
        INDArray v = roundTrip(Nd4j.createFromArray(vFlat).reshape('c', (long) batch, seqKV, headDim), dtype)
                .castTo(dtype);

        double[] qr = flat(q), kr = flat(k), vr = flat(v);
        Reference ref = reference(qr, kr, vr, null, batch, seqQ, seqKV, 1, 1, headDim, scale, causal);

        // Same oracle sanity as runGqaOverflow: the tied identical-row V reduces to the stored V.
        final double storedV = vr[0];
        for (double o : ref.out) {
            assertTrue(Double.isFinite(o), label + ": oracle itself is non-finite -- test construction bug");
            assertEquals(storedV, o, Math.max(1.0, Math.abs(storedV)) * 1e-9,
                    label + ": oracle (correctly normalized) should reduce tied identical-row V to vMagnitude");
        }

        INDArray[] withScores = execWithScores(q, v, k, null, scale, causal);
        INDArray noScores = execOutputOnly(q, v, k, null, scale, causal);

        double tol = oracleTol(dtype);
        for (Object[] route : new Object[][] {{"with-scores", withScores[0]}, {"no-scores", noScores}}) {
            String what = label + ": " + route[0];
            double[] got = flat((INDArray) route[1]);
            for (int i = 0; i < got.length; i++) {
                assertTrue(Double.isFinite(got[i]),
                        what + ": element " + i + " = " + got[i] + " (unnormalized/deferred P@V overflow -- "
                                + "FlashNormalizeBeforePv regression)");
            }
        }
        assertClose(ref.out, withScores[0], tol, label + ": with-scores output vs oracle");
        assertClose(ref.out, noScores, tol, label + ": no-scores output vs oracle");
        assertClose(ref.weights, withScores[1], tol, label + ": weights vs oracle");
        assertLogitsMatch(ref, withScores[2], tol, label);
    }

    /**
     * Deterministic (non-random) GQA decode construction that GUARANTEES a cross-tile rescale in
     * fusedGQADecodeKernel's {@code for (kvStart = 0; kvStart < maxKV; kvStart += 256)} loop
     * (FlashAttentionHelper.cu:1363), instead of merely making one likely with random K (see the
     * seqKV=517 random cases above). Q is the constant 1-vector; every K row within a tile shares
     * one scalar {@code c} per tile (kv in [0,256)/[256,512)/[512,517)), chosen so {@code
     * dot(Q,K) = headDim * c} and the post-scale score is exactly 0, 8, or 16 per tile (scale =
     * 1/sqrt(64) = 0.125, so {@code c = score / 8}).
     * <p>
     * {@code increasing=true} (tile scores 0, +8, +16): globalMax strictly increases at BOTH tile
     * boundaries (FlashAttentionHelper.cu:1432), forcing {@code tileRescale = exp(oldMax-newMax)
     * = exp(-8)} to apply to the carried globalSum -- and, on the deferred-reciprocal HALF path,
     * to sharedOutput -- at each boundary: the update branch, twice.
     * <p>
     * {@code increasing=false} (tile scores 16, +8, 0, the reverse order): globalMax is set once
     * by tile 0 and never updated again ({@code newMax == globalMax} at both later boundaries), so
     * {@code tileRescale == 1} and the no-update branch runs at both boundaries instead -- the
     * complementary path, otherwise uncovered by any existing test.
     * <p>
     * V is a per-tile constant ({@code (tileIndex+1)*1.0}, distinguishable across tiles) so a
     * wrong rescale/reweight visibly shifts the weighted-average output away from the oracle.
     * {@code reference()} is tile-agnostic (a single global max/sum pass over the whole seqKV
     * range), so any bug in either branch shows up as an ordinary oracle-tolerance failure here
     * without the test needing to model tiling itself.
     */
    private void runGqaTiledRescale(DataType dtype, boolean increasing, boolean causal, long seed, String label) {
        int batch = 2, seqQ = 1, seqKV = 517, numHeads = 4, numKvHeads = 2, headDim = 64;
        double scale = 1.0 / Math.sqrt(headDim);

        double[] tileScore = increasing ? new double[] {0.0, 8.0, 16.0} : new double[] {16.0, 8.0, 0.0};
        double[] tileC = new double[3];
        for (int t = 0; t < 3; t++) tileC[t] = tileScore[t] / (scale * headDim);

        double[] qFlat = new double[batch * seqQ * numHeads * headDim];
        for (int i = 0; i < qFlat.length; i++) qFlat[i] = 1.0;

        double[] kFlat = new double[batch * seqKV * numKvHeads * headDim];
        double[] vFlat = new double[batch * seqKV * numKvHeads * headDim];
        for (int b = 0; b < batch; b++) {
            for (int j = 0; j < seqKV; j++) {
                int tile = j / 256; // 0: [0,256) 1: [256,512) 2: [512,517)
                double c = tileC[tile];
                double vVal = tile + 1.0;
                for (int kv = 0; kv < numKvHeads; kv++) {
                    for (int d = 0; d < headDim; d++) {
                        int idx = ((b * seqKV + j) * numKvHeads + kv) * headDim + d;
                        kFlat[idx] = c;
                        vFlat[idx] = vVal;
                    }
                }
            }
        }

        INDArray q = roundTrip(Nd4j.createFromArray(qFlat).reshape('c', (long) batch, seqQ, numHeads, headDim), dtype)
                .castTo(dtype);
        INDArray k = roundTrip(Nd4j.createFromArray(kFlat).reshape('c', (long) batch, seqKV, numKvHeads, headDim), dtype)
                .castTo(dtype);
        INDArray v = roundTrip(Nd4j.createFromArray(vFlat).reshape('c', (long) batch, seqKV, numKvHeads, headDim), dtype)
                .castTo(dtype);

        double[] qr = flat(q), kr = flat(k), vr = flat(v);
        Reference ref = reference(qr, kr, vr, null, batch, seqQ, seqKV, numHeads, numKvHeads, headDim, scale, causal);

        INDArray[] withScores = execWithScores(q, v, k, null, scale, causal);
        INDArray noScores = execOutputOnly(q, v, k, null, scale, causal);

        assertBitIdentical(withScores[0], noScores, label + ": with-scores vs no-scores output (bit-identical)");

        double tol = oracleTol(dtype);
        assertClose(ref.out, withScores[0], tol, label + ": with-scores output vs oracle");
        assertClose(ref.out, noScores, tol, label + ": no-scores output vs oracle");
        assertClose(ref.weights, withScores[1], tol, label + ": weights vs oracle");
        assertLogitsMatch(ref, withScores[2], tol, label);
    }

    // ─────────────────────────────────────────────────────────────────────────────
    // Op execution (DynamicCustomOp.builder, directly controlling block.outputWidth()).
    // ─────────────────────────────────────────────────────────────────────────────

    /** One output only (no scores/logits computed): addOutputs(out). */
    private static INDArray execOutputOnly(INDArray q, INDArray v, INDArray k, INDArray vMask, double scale,
                                           boolean causal) {
        INDArray out = q.rank() == 4
                ? Nd4j.create(q.dataType(), q.size(0), q.size(1), q.size(2), q.size(3))
                : Nd4j.create(q.dataType(), q.size(0), q.size(1), v.size(2));
        DynamicCustomOp.DynamicCustomOpsBuilder builder = DynamicCustomOp.builder("dot_product_attention_v2");
        if (vMask == null) {
            builder.addInputs(q, v, k);
        } else {
            builder.addInputs(q, v, k, Nd4j.empty(q.dataType()), vMask);
        }
        DynamicCustomOp op = builder.addOutputs(out)
                .addFloatingPointArguments(scale, 0.0)
                .addBooleanArguments(causal, false, true)
                .build();
        Nd4j.exec(op);
        return out;
    }

    /** Output, weights and logits: addOutputs(out, scores, logits). */
    private static INDArray[] execWithScores(INDArray q, INDArray v, INDArray k, INDArray vMask, double scale,
                                             boolean causal) {
        long batch = q.size(0), seqQ = q.size(1), seqKV = k.size(1);
        INDArray out, scores, logits;
        if (q.rank() == 4) {
            long numHeads = q.size(2);
            out = Nd4j.create(q.dataType(), batch, seqQ, numHeads, q.size(3));
            scores = Nd4j.create(q.dataType(), batch, numHeads, seqQ, seqKV);
            logits = Nd4j.create(q.dataType(), batch, numHeads, seqQ, seqKV);
        } else {
            out = Nd4j.create(q.dataType(), batch, seqQ, v.size(2));
            scores = Nd4j.create(q.dataType(), batch, seqQ, seqKV);
            logits = Nd4j.create(q.dataType(), batch, seqQ, seqKV);
        }
        DynamicCustomOp.DynamicCustomOpsBuilder builder = DynamicCustomOp.builder("dot_product_attention_v2");
        if (vMask == null) {
            builder.addInputs(q, v, k);
        } else {
            builder.addInputs(q, v, k, Nd4j.empty(q.dataType()), vMask);
        }
        DynamicCustomOp op = builder.addOutputs(out, scores, logits)
                .addFloatingPointArguments(scale, 0.0)
                .addBooleanArguments(causal, false, true)
                .build();
        Nd4j.exec(op);
        return new INDArray[] {out, scores, logits};
    }

    // ─────────────────────────────────────────────────────────────────────────────
    // Double-precision reference. One implementation for both rank 3 (numHeads=numKvHeads=1)
    // and rank 4 GQA (numHeads = headsPerKvHead * numKvHeads).
    // ─────────────────────────────────────────────────────────────────────────────

    private static final class Reference {
        double[] out;     // [batch, seqQ, numHeads, headDim] row-major
        double[] weights; // [batch, numHeads, seqQ, seqKV] row-major
        double[] logits;  // [batch, numHeads, seqQ, seqKV] row-major; NEGATIVE_INFINITY where excluded
    }

    private static Reference reference(double[] q, double[] k, double[] v, double[] maskBits, int batch, int seqQ,
                                        int seqKV, int numHeads, int numKvHeads, int headDim, double scale,
                                        boolean causal) {
        int headsPerKvHead = numHeads / numKvHeads;
        int causalOffset = Math.max(seqKV - seqQ, 0);
        Reference ref = new Reference();
        ref.out = new double[batch * seqQ * numHeads * headDim];
        ref.weights = new double[batch * numHeads * seqQ * seqKV];
        ref.logits = new double[batch * numHeads * seqQ * seqKV];
        double[] rowLogits = new double[seqKV];
        for (int b = 0; b < batch; b++) {
            for (int h = 0; h < numHeads; h++) {
                int kvHead = h / headsPerKvHead;
                for (int i = 0; i < seqQ; i++) {
                    double max = Double.NEGATIVE_INFINITY;
                    for (int j = 0; j < seqKV; j++) {
                        boolean excluded = causal && j > i + causalOffset;
                        if (!excluded && maskBits != null && maskBits[b * seqKV + j] == 0.0) {
                            excluded = true;
                        }
                        if (excluded) {
                            rowLogits[j] = Double.NEGATIVE_INFINITY;
                            continue;
                        }
                        double dot = 0.0;
                        for (int d = 0; d < headDim; d++) {
                            double qv = q[((b * seqQ + i) * numHeads + h) * headDim + d];
                            double kv = k[((b * seqKV + j) * numKvHeads + kvHead) * headDim + d];
                            dot += qv * kv;
                        }
                        rowLogits[j] = scale * dot;
                        max = Math.max(max, rowLogits[j]);
                    }
                    double sum = 0.0;
                    for (int j = 0; j < seqKV; j++) {
                        sum += rowLogits[j] == Double.NEGATIVE_INFINITY ? 0.0 : Math.exp(rowLogits[j] - max);
                    }
                    int wBase = ((b * numHeads + h) * seqQ + i) * seqKV;
                    int oBase = ((b * seqQ + i) * numHeads + h) * headDim;
                    for (int j = 0; j < seqKV; j++) {
                        ref.logits[wBase + j] = rowLogits[j];
                        double w = (rowLogits[j] == Double.NEGATIVE_INFINITY || sum == 0.0)
                                ? 0.0 : Math.exp(rowLogits[j] - max) / sum;
                        ref.weights[wBase + j] = w;
                        for (int d = 0; d < headDim; d++) {
                            double vv = v[((b * seqKV + j) * numKvHeads + kvHead) * headDim + d];
                            ref.out[oBase + d] += w * vv;
                        }
                    }
                }
            }
        }
        return ref;
    }

    // ─────────────────────────────────────────────────────────────────────────────
    // Random, rounding and assertion helpers.
    // ─────────────────────────────────────────────────────────────────────────────

    /** Fresh Gaussian DOUBLE data, scaled to keep dot products well within HALF's exponent range. */
    private static INDArray randomDouble(long seed, long... shape) {
        Random r = new Random(seed);
        long len = 1;
        for (long s : shape) len *= s;
        double[] flat = new double[(int) len];
        for (int i = 0; i < flat.length; i++) {
            flat[i] = r.nextGaussian() * 0.3;
        }
        return Nd4j.createFromArray(flat).reshape('c', shape);
    }

    /** The double value an array of {@code dtype} would hold after one round-trip through that dtype --
     * i.e. the exact (already-rounded) input the production op itself sees. */
    private static INDArray roundTrip(INDArray doubleArr, DataType dtype) {
        return doubleArr.castTo(dtype).castTo(DataType.DOUBLE);
    }

    /** Row-major values of any layout, in double (exact for HALF/BFLOAT16/FLOAT -> DOUBLE). */
    private static double[] flat(INDArray arr) {
        return arr.castTo(DataType.DOUBLE).dup('c').data().asDouble();
    }

    /** Exact (0 ULP) equality: requesting scores/logits must not perturb the attention output at all. */
    private static void assertBitIdentical(INDArray expected, INDArray actual, String what) {
        double[] e = flat(expected);
        double[] a = flat(actual);
        assertEquals(e.length, a.length, what + ": length");
        for (int i = 0; i < e.length; i++) {
            assertEquals(e[i], a[i], 0.0, what + ": element " + i + " not bit-identical");
        }
    }

    private static void assertClose(double[] expected, INDArray actual, double tol, String what) {
        double[] got = flat(actual);
        assertEquals(expected.length, got.length, what + ": length");
        for (int i = 0; i < got.length; i++) {
            assertFalse(Double.isNaN(got[i]), what + ": NaN at " + i);
            assertEquals(expected[i], got[i], tol * Math.max(1.0, Math.abs(expected[i])), what + ": element " + i);
        }
    }

    /**
     * Kept positions must match the oracle's pre-softmax logit within tolerance; excluded positions are
     * only checked to be very large and negative (either true -inf or a large finite sentinel -- the
     * exact bit pattern was not confirmed in production, see the class javadoc). The corresponding
     * weight being (tolerance-close to) zero at those same positions is already checked by the
     * {@code assertClose(ref.weights, withScores[1], ...)} call the caller makes against the real op
     * output; re-deriving that from {@code ref.weights} here would only re-check this test's own oracle
     * array, not the production op, so it is intentionally not duplicated.
     */
    private static void assertLogitsMatch(Reference ref, INDArray logitsOut, double tol, String label) {
        double[] got = flat(logitsOut);
        assertEquals(ref.logits.length, got.length, label + ": logits length");
        for (int i = 0; i < got.length; i++) {
            if (ref.logits[i] == Double.NEGATIVE_INFINITY) {
                assertTrue(got[i] < -1.0e4 || Double.isInfinite(got[i]),
                        label + ": excluded logit[" + i + "] = " + got[i] + " is not a large negative sentinel");
            } else {
                assertFalse(Double.isNaN(got[i]), label + ": logit[" + i + "] is NaN");
                assertEquals(ref.logits[i], got[i], tol * Math.max(1.0, Math.abs(ref.logits[i])),
                        label + ": kept logit[" + i + "]");
            }
        }
    }
}
