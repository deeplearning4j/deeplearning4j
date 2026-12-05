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
package org.eclipse.deeplearning4j.nd4j.autodiff.samediff;

/**
 * Pure-Java replica of the native CUDA reduction/normalization block order and fold
 * association (libnd4j/include/graph/kernelspec/ReduceBlock.{h,cpp} and
 * KernelTemplates.h's {@code nativeReduceOrder} / {@code nativeNormOrder} /
 * {@code foldTrees} / {@code foldMerge}), so any JVM — including one with no CUDA
 * backend loaded, such as Vulkan's — can compute the exact association native CUDA
 * folds a reduction's partials in, and replay it over already element-order, already
 * "mapped" values to produce a result bit-identical to native CUDA's.
 *
 * <p>ADR-0141 mandates one definition read by every backend, never a value a
 * lane invents on its own. The order ({@link Order#lanes}, {@link Order#group},
 * {@link Order#blocks}) is a pure function of a row's block spec and the reduced
 * length (plus, for REDUCE rows, whether the reduction spans every axis — the native
 * GRID-kernel test, {@code rankOf() == dims.size()}, mirrored by
 * {@link #reduceOrder(BlockSpec, long, int, int)}). This class is that function, hand-
 * ported field for field from the C++ side, and a change there must be mirrored here: nothing
 * checks the two against each other. No DSP_DIAG line reports the order a compiled reduction
 * used (the order is chosen centrally, RowDispatchStages.cpp:50/61, and never logged), so there
 * is no capture-based cross-check, and {@code TritonReduceRawBitParityTest} uses this oracle only
 * as a self-check that a valid block exists for a length; its raw-bit comparison against native
 * CUDA is what proves the lane's order.
 */
public final class ReduceOrderOracle {

    private ReduceOrderOracle() {
    }

    // ───────────────────────── ReduceBlockSpec (ReduceBlock.h / .cpp) ─────────────────────────

    /** One tier of {@link BlockSpec#tiers}: from {@code fromLength} reduced elements on, the
     *  block is {@code threads} wide. (The native side also allows an environment-variable
     *  override per tier; this oracle always uses the tier's own default, which is what every
     *  regression/benchmark run in this repo uses unless it explicitly overrides the env var —
     *  a caller comparing against an overridden run must account for that itself.) */
    public static final class Tier {
        final long fromLength;
        final int threads;

        public Tier(long fromLength, int threads) {
            this.fromLength = fromLength;
            this.threads = threads;
        }
    }

    public static final class BlockSpec {
        final Tier[] tiers;
        final int maxThreads;
        final boolean fitRow;
        final int group;
        final int maxBlocks;

        public BlockSpec(Tier[] tiers, int maxThreads, boolean fitRow, int group, int maxBlocks) {
            this.tiers = tiers;
            this.maxThreads = maxThreads;
            this.fitRow = fitRow;
            this.group = group;
            this.maxBlocks = maxBlocks;
        }
    }

    private static final int WARP_GROUP = 32;

    /** {@code reduceKernelBlock()} — every {@code reduce_*} row, plus {@code argmax}/{@code
     *  argmin}: the power of two from 32 to 256 that covers the reduced length, group 0 (one
     *  tree over the whole block), spread across up to 512 blocks when the reduction covers
     *  every axis. */
    public static final BlockSpec REDUCE_KERNEL_BLOCK = new BlockSpec(
            new Tier[] {new Tier(0, 32), new Tier(33, 64), new Tier(65, 128), new Tier(129, 256)},
            0, false, 0, 512);

    /** {@code softmaxRowBlock()}: BLOCK_SIZE_SOFTMAX (256) under 512 elements, BLOCK_SIZE_SOFTMAX_LARGE
     *  (512) from 512 on, capped at the kernels' 256-thread launch bound, warp-grouped. */
    public static final BlockSpec SOFTMAX_ROW_BLOCK = new BlockSpec(
            new Tier[] {new Tier(0, 256), new Tier(512, 512)}, 256, false, WARP_GROUP, 0);

    /** {@code layerNormRowBlock()}: 256 / 512 / 1024 threads by row width, a shorter row only the
     *  warps that cover it (fitRow), warp-grouped. */
    public static final BlockSpec LAYER_NORM_ROW_BLOCK = new BlockSpec(
            new Tier[] {new Tier(0, 256), new Tier(257, 512), new Tier(513, 1024)}, 0, true, WARP_GROUP, 0);

    /** {@code rmsNormRowBlock()}: BLOCK_SIZE_RMS_NORM_LINEAR (256), warp-grouped. */
    public static final BlockSpec RMS_NORM_ROW_BLOCK = new BlockSpec(
            new Tier[] {new Tier(0, 256)}, 0, false, WARP_GROUP, 0);

    private static boolean isPowerOfTwo(long v) {
        return v > 0 && (v & (v - 1)) == 0;
    }

    private static int nextPowerOfTwo(int v) {
        int p = 1;
        while (p < v) p <<= 1;
        return p;
    }

    /** {@code resolveReduceBlock(spec, length, launch)} — ReduceBlock.cpp. */
    public static Order resolveBlock(BlockSpec spec, long length, boolean grid) {
        if (length < 0) throw new IllegalArgumentException("reduction block: negative reduced length");
        if (spec.tiers.length == 0) throw new IllegalArgumentException("reduction block: the spec states no block");
        Tier tier = spec.tiers[0];
        for (Tier t : spec.tiers) if (length >= t.fromLength) tier = t;
        int threads = tier.threads;
        if (spec.maxThreads > 0 && threads > spec.maxThreads) threads = spec.maxThreads;
        if (spec.fitRow && length < threads) {
            long groups = (length + spec.group - 1) / spec.group;
            threads = (int) (groups < 1 ? spec.group : groups * spec.group);
        }
        if (spec.group != 0 && threads % spec.group != 0) {
            throw new IllegalStateException(
                    "reduction block: " + threads + " threads are not whole groups of " + spec.group);
        }
        int lanes;
        if (isPowerOfTwo(threads)) {
            lanes = threads;
        } else if (threads >= length) {
            lanes = nextPowerOfTwo(threads);
        } else {
            throw new IllegalStateException("reduction block: a block of " + threads
                    + " threads is not a power of two and does not cover the " + length + "-element slice");
        }
        int group = lanes == 0 ? 0 : (spec.group == 0 ? lanes : spec.group);
        int blocks = 1;
        if (grid && spec.maxBlocks > 1 && length > threads) {
            blocks = (int) Math.min((length + threads - 1) / threads, spec.maxBlocks);
        }
        return new Order(lanes, group, blocks);
    }

    // ───────────────────────── ReduceOrder (KernelTemplates.h) ─────────────────────────

    /** The order every lane that reproduces the native association folds a slice's partials
     *  in: {@code lanes} partials per block (a power of two), merged by {@code group}-wide
     *  trees, across {@code blocks} such blocks for a reduction spread over a grid. */
    public static final class Order {
        public final int lanes;
        public final int group;
        public final int blocks;

        public Order(int lanes, int group, int blocks) {
            this.lanes = lanes;
            this.group = group;
            this.blocks = blocks;
        }

        @Override
        public String toString() {
            return "{" + lanes + ", " + group + ", " + blocks + "}";
        }

        @Override
        public boolean equals(Object o) {
            if (!(o instanceof Order)) return false;
            Order other = (Order) o;
            return lanes == other.lanes && group == other.group && blocks == other.blocks;
        }

        @Override
        public int hashCode() {
            return (lanes * 31 + group) * 31 + blocks;
        }
    }

    /** {@code nativeReduceOrder}: GRID when the reduction covers every axis
     *  ({@code axesSize == inputRank}, mirroring {@code NDArray::reduceAlongDimension}'s
     *  {@code rankOf() == dims.size()} scalar/GRID-kernel test), else BLOCK. */
    public static Order reduceOrder(BlockSpec rowBlock, long count, int axesSize, int inputRank) {
        boolean grid = axesSize == inputRank;
        return resolveBlock(rowBlock, count, grid);
    }

    /** {@code nativeNormOrder}: a normalization's row kernel always runs one block per row. */
    public static Order normOrder(BlockSpec rowBlock, long count) {
        return resolveBlock(rowBlock, count, false);
    }

    // ───────────────────────── Monoids (ReduceContract.h) ─────────────────────────

    public enum Monoid { SUM, PROD, MAX, MIN, ARGMAX, ARGMIN }

    public static boolean isIndexMonoid(Monoid m) {
        return m == Monoid.ARGMAX || m == Monoid.ARGMIN;
    }

    /** The fold's start value: 0 for SUM, 1 for PROD skip neither; +-infinity for
     *  MAX/MIN/ARGMAX/ARGMIN so the first real element always "wins" the ordered
     *  comparison and a NaN element never does. */
    public static double start(Monoid m) {
        switch (m) {
            case SUM: return 0.0;
            case PROD: return 1.0;
            case MAX: return Double.NEGATIVE_INFINITY;
            case MIN: return Double.POSITIVE_INFINITY;
            case ARGMAX: return Double.NEGATIVE_INFINITY;
            case ARGMIN: return Double.POSITIVE_INFINITY;
            default: throw new IllegalArgumentException("unknown monoid " + m);
        }
    }

    /** combine(old, element) for a value monoid — ops.h's sd_max/sd_min: an ordered ("element
     *  OP old ? element : old") comparison, so a NaN element is skipped (never replaces old).
     *  Reused for merge (two already-folded partials): SUM/PROD/MAX/MIN are associative and
     *  commutative, so merging two partials is the same operation as folding one more element
     *  into an accumulator (KernelTemplates.h foldMerge's {@code graphs.merge} is the same
     *  expression graph as foldStep's {@code graphs.step} for every one-pass monoid row in the
     *  shared catalog). */
    public static double combine(Monoid m, double old, double element) {
        switch (m) {
            case SUM: return old + element;
            case PROD: return old * element;
            case MAX: return element > old ? element : old;
            case MIN: return element < old ? element : old;
            default: throw new IllegalArgumentException("index monoids combine via pick(), not combine()");
        }
    }

    /** pick(monoid, oldValue, oldIndex, newValue, newIndex) — ReduceContract.h: "ARGMAX and
     *  ARGMIN accumulate the position of the first maximal / minimal non-NaN mapped element ...
     *  ties to the lowest position". The comparison is ordered (NaN never wins), and on an exact
     *  tie the old (lower-position / lower-half) side is kept. */
    public static double[] pick(Monoid m, double oldValue, double oldIndex, double newValue, double newIndex) {
        boolean takeNew;
        if (m == Monoid.ARGMAX) takeNew = newValue > oldValue;
        else if (m == Monoid.ARGMIN) takeNew = newValue < oldValue;
        else throw new IllegalArgumentException("pick() is only for index monoids, got " + m);
        return takeNew ? new double[] {newValue, newIndex} : new double[] {oldValue, oldIndex};
    }

    // ───────────────────────── The fold replay (KernelTemplates.h) ─────────────────────────

    /**
     * Folds {@code mapped} — the reduced slice's elements, already passed through the
     * reduction's own "map" step and in the C order of the reduced axes — into the single
     * scalar native CUDA produces for {@code order}, by replaying the exact per-lane strided
     * fold (foldStep) and hierarchical group/cross-group tree merge (foldTrees, foldMerge),
     * including the second grid-level merge over block partials when {@code order.blocks > 1}
     * (ReduceBlock.h: "the block results merge as one block's partials do").
     *
     * <p>For an index monoid ({@code ARGMAX}/{@code ARGMIN}), the index tracked for
     * {@code mapped[i]} is {@code i} — the position in {@code mapped}, matching
     * ReduceContract.h's "position ... in the C order of the reduced axes".
     */
    public static double fold(double[] mapped, Order order, Monoid monoid) {
        int lanes = order.lanes;
        int group = order.group;
        int blocks = Math.max(order.blocks, 1);
        int count = mapped.length;

        if (blocks == 1) {
            double[] idx = isIndexMonoid(monoid) ? new double[lanes] : null;
            double[] partials = stridedLanePartials(mapped, null, 0, lanes, lanes, count, monoid, idx);
            return treeMerge(partials, idx, lanes, group, monoid)[0];
        }

        // Grid: S = blocks * lanes parallel streams; global lane g = b*lanes + t folds
        // elements g, g+S, g+2S, ... Block b owns lanes [b*lanes, (b+1)*lanes).
        int stride = blocks * lanes;
        double[] blockResults = new double[blocks];
        double[] blockIndices = isIndexMonoid(monoid) ? new double[blocks] : null;
        for (int b = 0; b < blocks; b++) {
            double[] idx = isIndexMonoid(monoid) ? new double[lanes] : null;
            double[] partials = stridedLanePartials(mapped, null, b * lanes, stride, lanes, count, monoid, idx);
            double[] merged = treeMerge(partials, idx, lanes, group, monoid);
            blockResults[b] = merged[0];
            if (blockIndices != null) blockIndices[b] = merged[1];
        }

        // Second level: the `blocks` block results merge exactly as one block's own `lanes`
        // partials do — a strided fold with stride `lanes` (padding lanes past `blocks` with
        // the start value), then the same group tree.
        double[] idx2 = isIndexMonoid(monoid) ? new double[lanes] : null;
        double[] partials2 =
                stridedLanePartials(blockResults, blockIndices, 0, lanes, lanes, blocks, monoid, idx2);
        return treeMerge(partials2, idx2, lanes, group, monoid)[0];
    }

    /** For each lane t in [0, width), combine {@code data[base+t]}, {@code data[base+t+stride]},
     *  ... (while the position is < {@code bound}) in index order, starting from the monoid's
     *  start value. {@code candidateIdx}, when non-null, is the index to credit the element at
     *  {@code data[pos]} with (second-level block-result merging: the credited index is the
     *  position in the *original* array the block's winner came from, not {@code pos} itself);
     *  null credits {@code pos} itself (first-level folding over raw elements). */
    private static double[] stridedLanePartials(double[] data, double[] candidateIdx, int base, int stride,
            int width, int bound, Monoid monoid, double[] outIdx) {
        double[] out = new double[width];
        boolean indexMonoid = isIndexMonoid(monoid);
        for (int t = 0; t < width; t++) {
            double acc = start(monoid);
            double accIdx = 0;
            for (int pos = base + t; pos < bound; pos += stride) {
                if (indexMonoid) {
                    double candidate = candidateIdx != null ? candidateIdx[pos] : pos;
                    double[] picked = pick(monoid, acc, accIdx, data[pos], candidate);
                    acc = picked[0];
                    accIdx = picked[1];
                } else {
                    acc = combine(monoid, acc, data[pos]);
                }
            }
            out[t] = acc;
            if (outIdx != null) outIdx[t] = accIdx;
        }
        return out;
    }

    /** Hierarchical tree merge over a {@code width}-wide partials array (a power of two): a
     *  binary tree over each {@code group}-wide chunk, then one tree over the resulting
     *  {@code width/group} chunk totals (KernelTemplates.h foldTrees; group == width collapses
     *  to a single flat tree, which is every REDUCE row's case since {@code reduceKernelBlock()}
     *  states group 0 i.e. {@code block.group == block.lanes}). Returns {@code {value}} for a
     *  value monoid or {@code {value, index}} for an index monoid. */
    private static double[] treeMerge(double[] values, double[] indices, int width, int group, Monoid monoid) {
        double[] v = values.clone();
        double[] ix = indices == null ? null : indices.clone();
        int g = Math.min(group, width);
        int groups = width / g;

        for (int c = 0; c < groups; c++) {
            int base = c * g;
            for (int span = g; span > 1; span /= 2) {
                int half = span / 2;
                for (int i = 0; i < half; i++) mergeInto(v, ix, base + i, base + i + half, monoid);
            }
        }

        double[] totals = new double[groups];
        double[] totalsIdx = ix == null ? null : new double[groups];
        for (int c = 0; c < groups; c++) {
            totals[c] = v[c * g];
            if (totalsIdx != null) totalsIdx[c] = ix[c * g];
        }
        for (int span = groups; span > 1; span /= 2) {
            int half = span / 2;
            for (int i = 0; i < half; i++) mergeInto(totals, totalsIdx, i, i + half, monoid);
        }
        return totalsIdx != null ? new double[] {totals[0], totalsIdx[0]} : new double[] {totals[0]};
    }

    private static void mergeInto(double[] v, double[] ix, int lo, int hi, Monoid monoid) {
        if (ix != null) {
            double[] picked = pick(monoid, v[lo], ix[lo], v[hi], ix[hi]);
            v[lo] = picked[0];
            ix[lo] = picked[1];
        } else {
            v[lo] = combine(monoid, v[lo], v[hi]);
        }
    }
}
