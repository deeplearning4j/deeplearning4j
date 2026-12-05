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

import lombok.extern.slf4j.Slf4j;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.execution.DspDebugger;
import org.nd4j.autodiff.samediff.execution.DspPlanAssertions;
import org.nd4j.autodiff.samediff.execution.GraphExecutionMode;
import org.nd4j.autodiff.samediff.internal.InferenceSession;
import org.nd4j.common.config.ND4JSystemProperties;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Environment;
import org.nd4j.linalg.factory.Nd4j;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.LinkedHashMap;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.Random;
import java.util.function.Supplier;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * Raw-bit parity gate for standalone REDUCE rows in the Triton lane (the {@code reduce_*} /
 * {@code argmax} / {@code argmin} KernelSpec rows). The central dispatcher admits and emits them
 * ({@code admitStreamedReduce}, KernelTemplates.h:2440, reached from RowDispatchTemplates.h:678)
 * with the fold order {@code nativeReduceOrder} chooses (KernelTemplates.h:538); the Triton lane
 * only translates the primitives. This class is the only raw-bit test of that path for a
 * standalone REDUCE op: {@code TritonKernelExprLaneParityTest} is scoped to the scalar ExprOp
 * tier only (elementwise), and {@code TritonOrderedReductionCorrectnessTest} checks the same
 * reductions against native within a tolerance. {@code DspNormalizationBitExactTest} compiles REDUCE only
 * as the inner pass of a NORMALIZATION row (softmax / layer_norm / rms_norm), never a
 * standalone {@code reduce_*} row.
 *
 * <p>Native CUDA as compiled is the reference, exactly as ADR-0136 §A.11 requires: a
 * compiled Triton island must reproduce it bit for bit, or the row must stay native.
 * Coverage:
 * <ul>
 *   <li>Every float-admitted REDUCE row ({@link RowOp}); this class's {@code DtypeCase}
 *       matrix stays float-only (HALF / BFLOAT16 / DOUBLE). The central INTEGRAL/BOOL
 *       accumulator admission matches the
 *       shared catalog's {@code reduce_sum}/{@code reduce_max}/
 *       {@code reduce_min}/{@code reduce_prod} rows ({@code dtypes(kFloatTypes |
 *       KDT_INTEGER_TYPES | KDT_BOOL)}) and the {@code reduce_mean}/{@code reduce_norm1}/
 *       {@code reduce_norm2}/{@code reduce_sqnorm}/{@code reduce_norm_max} rows
 *       ({@code dtypes(kFloatTypes | KDT_INTEGER_TYPES)}, via
 *       {@code reduceFloatFamilyMixedInputSignature}'s {@code OUTPUT_AGGREGATE}); integer-
 *       and bool-input REDUCE coverage lives in {@code KernelReduceBoolAndAggregateParityTest}
 *       and {@code TritonWideIndexFusedElementwiseTest}, not in this float-only matrix.</li>
 *   <li>The GRID-cap boundary lengths from the M3 dispatch, reduced over every axis
 *       (the native scalar/GRID-kernel selection, {@code rankOf() == dims.size()}).</li>
 *   <li>A BLOCK case (a non-full axis set, so the native per-slice kernel) with
 *       {@code keepDims} on a permuted, non-contiguous view.</li>
 *   <li>HALF / BFLOAT16 / DOUBLE in addition to FLOAT.</li>
 *   <li>{@code reduce_variance} / {@code reduce_stdev}: confirms they admit the Triton
 *       lane (KernelTemplates.h {@code admitStreamedReduce} routes them through the one
 *       MOMENTS pass {@code momentsVarianceProgram} builds, the same online (count, mean,
 *       M2) association native's {@code SummaryStatsReduce::update()} folds — there is no
 *       separate two-pass expansion left to disagree with native's association) and that
 *       the compiled island's raw bits match native exactly, including across a
 *       multi-block GRID whose block partials merge the same way native's last block
 *       does.</li>
 *   <li>{@code argmax}/{@code argmin} with NaN at the first, last, middle and every
 *       position, proving the index-start edge agrees with native (ties to the lowest
 *       position; the FIRST NaN wins, wherever it sits (ADR-0182); an all-NaN slice settles
 *       at position 0 because its first NaN is there).</li>
 * </ul>
 *
 * <p>{@code mean_square} (also in the shared catalog) is excluded: its row is
 * {@code ReduceAxesArg::LAST_AXIS}-only (no axis operand at all), so it does not fit this
 * class's axis-parameterized harness and is outside the M3 dispatch's named row list.
 *
 * <p><b>Run:</b>
 * <pre>
 *   cd platform-tests &amp;&amp; mvn test \
 *       -Dtest=TritonReduceRawBitParityTest \
 *       -Dbackend.artifactId=nd4j-cuda-12.9 \
 *       2&gt;&amp;1 | tee /tmp/triton-reduce-raw-bit-parity.log
 * </pre>
 */
@Slf4j
@Tag("dsp")
@DisplayName("Triton REDUCE raw-bit parity against native CUDA")
public class TritonReduceRawBitParityTest {

    /** Fewer replay steps than DspNormalizationBitExactTest's 18: this class multiplies
     *  cases across 14 lengths x 12 rows, so the replay-stability check (every step must
     *  still match) trades step count for case breadth while still proving the island
     *  survives more than one replay. */
    private static final int TRITON_STEPS = 3;
    private static final String TRITON_INCLUDE_TYPES = "REDUCTION,ELEMENTWISE";

    /** The M3 dispatch's GRID-cap boundary lengths: 1, 31 and 255 sit just under a tier
     *  edge or warp multiple; 256/257 straddle a tier edge; 1000/4097 are arbitrary
     *  non-power-of-two interior lengths; 65535/65536/65537 and 131071/131072/131073
     *  straddle the 512-block grid cap's effect at larger scales; 300001 exercises a
     *  reduction far past every tier. */
    private static final long[] BOUNDARY_LENGTHS =
            {1, 31, 255, 256, 257, 1000, 4097, 65535, 65536, 65537, 131071, 131072, 131073, 300001};

    @BeforeEach
    public void setUp() {
        System.setProperty(ND4JSystemProperties.DYNAMIC_SHAPE_PLAN_ENABLED, "true");
        InferenceSession.setDynamicShapePlanEnabled(true);
    }

    enum RowOp { SUM, MEAN, MAX, MIN, PROD, NORM1, NORM2, SQNORM, NORMMAX, LOGSUMEXP, ARGMAX, ARGMIN }

    private static boolean isIndexOp(RowOp op) {
        return op == RowOp.ARGMAX || op == RowOp.ARGMIN;
    }

    private static SDVariable apply(RowOp op, SDVariable x, boolean keepDims, long... axes) {
        switch (op) {
            case SUM: return x.sum("out", keepDims, axes);
            case MEAN: return x.mean("out", keepDims, axes);
            case MAX: return x.max("out", keepDims, axes);
            case MIN: return x.min("out", keepDims, axes);
            case PROD: return x.prod("out", keepDims, axes);
            case NORM1: return x.norm1("out", keepDims, axes);
            case NORM2: return x.norm2("out", keepDims, axes);
            case SQNORM: return x.getSameDiff().math().squaredNorm("out", x, keepDims, axes);
            case NORMMAX: return x.normmax("out", keepDims, axes);
            case LOGSUMEXP: return x.getSameDiff().math().logSumExp("out", x, axes);
            case ARGMAX: return x.argmax("out", keepDims, axes);
            case ARGMIN: return x.argmin("out", keepDims, axes);
            default: throw new IllegalArgumentException("unhandled row " + op);
        }
    }

    // ───────────────────────── deterministic inputs ─────────────────────────

    /** Reproducible mixed-sign data in [-2, 2), seeded per case so a case's failure is
     *  reproducible without depending on wall-clock or JVM entropy. */
    private static float[] deterministicData(long length, long seed) {
        Random random = new Random(seed);
        float[] data = new float[(int) length];
        for (int i = 0; i < data.length; i++) data[i] = (random.nextFloat() - 0.5f) * 4f;
        return data;
    }

    // ───────────────────────── Test A: GRID full-axis reduce over the boundary lengths ─────

    static final class GridCase {
        final RowOp op;
        final long length;

        GridCase(RowOp op, long length) {
            this.op = op;
            this.length = length;
        }

        @Override
        public String toString() {
            return op + "_L" + length;
        }
    }

    static Stream<GridCase> gridCases() {
        List<GridCase> cases = new ArrayList<>();
        for (RowOp op : RowOp.values()) {
            for (long length : BOUNDARY_LENGTHS) cases.add(new GridCase(op, length));
        }
        return cases.stream();
    }

    @ParameterizedTest(name = "{0}")
    @MethodSource("gridCases")
    @DisplayName("GRID full-axis reduce: every row x every boundary length, FLOAT")
    public void testGridFullReduceBoundaryLengths(GridCase c) {
        // The oracle's order computation must be well defined for this length on the
        // shared reduce_* block spec before we even ask native/Triton to run it — a
        // cheap, CUDA-free self-check that the C++-ported block resolution
        // (ReduceOrderOracle.resolveBlock) agrees there IS a valid GRID order here.
        ReduceOrderOracle.Order predicted =
                ReduceOrderOracle.reduceOrder(ReduceOrderOracle.REDUCE_KERNEL_BLOCK, c.length, 1, 1);
        assertTrue(predicted.lanes > 0, c + ": oracle predicts no valid block for length " + c.length);

        float[] input = deterministicData(c.length, c.op.ordinal() * 1_000_003L + c.length);
        Supplier<SameDiff> factory = () -> {
            SameDiff sd = SameDiff.create();
            SDVariable x = sd.placeHolder("input", DataType.FLOAT, c.length);
            apply(c.op, x, false, 0);
            return sd;
        };
        Map<String, INDArray> placeholders = new LinkedHashMap<>();
        placeholders.put("input", Nd4j.createFromArray(input));
        try {
            if (isIndexOp(c.op)) {
                assertTritonMatchesNativeLong(c.toString(), factory, placeholders, true);
            } else {
                assertTritonMatchesNativeFloat(c.toString(), factory, placeholders, true);
            }
        } finally {
            placeholders.get("input").close();
        }
    }

    // ───────────────────────── Test B: BLOCK, multi-axis, keepDims, permuted view ─────────

    private static final long[] BLOCK_LENGTHS = {1, 31, 256, 257, 4097, 65536, 131073};
    private static final RowOp[] BLOCK_OPS =
            {RowOp.SUM, RowOp.MEAN, RowOp.MAX, RowOp.MIN, RowOp.ARGMAX, RowOp.ARGMIN, RowOp.NORM2};

    static final class BlockCase {
        final RowOp op;
        final long length;

        BlockCase(RowOp op, long length) {
            this.op = op;
            this.length = length;
        }

        @Override
        public String toString() {
            return op + "_L" + length;
        }
    }

    static Stream<BlockCase> blockCases() {
        List<BlockCase> cases = new ArrayList<>();
        for (RowOp op : BLOCK_OPS) for (long length : BLOCK_LENGTHS) cases.add(new BlockCase(op, length));
        return cases.stream();
    }

    /**
     * Shape [2, 3, length] reduced along axes {0, 2} (BLOCK: 2 of 3 axes, never the
     * native scalar/GRID kernel), keepDims=true, fed from a permuted, non-contiguous
     * view: the placeholder's actual value is {@code base.permute(2, 0, 1)} of a
     * [length, 2, 3]-shaped base array, so the lane reads a strided buffer, not a
     * freshly packed one.
     */
    @ParameterizedTest(name = "{0}")
    @MethodSource("blockCases")
    @DisplayName("BLOCK multi-axis reduce, keepDims, permuted view: representative rows x lengths")
    public void testBlockMultiAxisKeepDimsStridedView(BlockCase c) {
        ReduceOrderOracle.Order predicted =
                ReduceOrderOracle.reduceOrder(ReduceOrderOracle.REDUCE_KERNEL_BLOCK, c.length, 2, 3);
        assertTrue(predicted.lanes > 0, c + ": oracle predicts no valid block for length " + c.length);

        int len = (int) c.length;
        float[] flat = deterministicData(2L * 3L * len, c.op.ordinal() * 7_000_001L + c.length);
        INDArray base = Nd4j.createFromArray(flat).reshape(len, 2, 3);
        INDArray view = base.permute(2, 0, 1); // shape [3, len, 2], non-contiguous
        // The graph's declared placeholder shape must match the fed value's shape.
        Supplier<SameDiff> factory = () -> {
            SameDiff sd = SameDiff.create();
            SDVariable x = sd.placeHolder("input", DataType.FLOAT, 3, c.length, 2);
            apply(c.op, x, true, 0, 2);
            return sd;
        };
        Map<String, INDArray> placeholders = new LinkedHashMap<>();
        placeholders.put("input", view);
        try {
            if (isIndexOp(c.op)) {
                assertTritonMatchesNativeLong(c.toString(), factory, placeholders, true);
            } else {
                assertTritonMatchesNativeFloat(c.toString(), factory, placeholders, true);
            }
        } finally {
            base.close();
        }
    }

    // ───────────────────────── Test C: dtype sweep ─────────────────────────

    private static final long[] DTYPE_LENGTHS = {1, 256, 4097, 65536};
    private static final RowOp[] DTYPE_OPS = {RowOp.SUM, RowOp.MAX, RowOp.ARGMAX};

    static final class DtypeCase {
        final RowOp op;
        final long length;
        final DataType dtype;

        DtypeCase(RowOp op, long length, DataType dtype) {
            this.op = op;
            this.length = length;
            this.dtype = dtype;
        }

        @Override
        public String toString() {
            return op + "_L" + length + "_" + dtype;
        }
    }

    static Stream<DtypeCase> dtypeCases() {
        List<DtypeCase> cases = new ArrayList<>();
        for (DataType dt : new DataType[] {DataType.HALF, DataType.BFLOAT16, DataType.DOUBLE}) {
            for (RowOp op : DTYPE_OPS) for (long length : DTYPE_LENGTHS) cases.add(new DtypeCase(op, length, dt));
        }
        return cases.stream();
    }

    @ParameterizedTest(name = "{0}")
    @MethodSource("dtypeCases")
    @DisplayName("GRID full-axis reduce: HALF / BFLOAT16 / DOUBLE")
    public void testDtypeSweep(DtypeCase c) {
        float[] baseData = deterministicData(c.length, c.op.ordinal() * 13_000_001L + c.length + c.dtype.ordinal());
        Supplier<SameDiff> factory = () -> {
            SameDiff sd = SameDiff.create();
            SDVariable x = sd.placeHolder("input", c.dtype, c.length);
            apply(c.op, x, false, 0);
            return sd;
        };
        Map<String, INDArray> placeholders = new LinkedHashMap<>();
        placeholders.put("input", Nd4j.createFromArray(baseData).castTo(c.dtype));
        try {
            if (isIndexOp(c.op)) {
                assertTritonMatchesNativeLong(c.toString(), factory, placeholders, true);
            } else {
                assertTritonMatchesNativeFloat(c.toString(), factory, placeholders, true);
            }
        } finally {
            placeholders.get("input").close();
        }
    }

    // ───────────────────────── Test D: variance / stdev admit-and-correct ────────────────

    @ParameterizedTest(name = "variance_biased{0}_corrected{1}")
    @MethodSource("varianceFlags")
    @DisplayName("reduce_variance / reduce_stdev admit the Triton lane and match native bit for bit")
    public void testVarianceStdevAdmitsIslandAndCorrect(boolean biased, boolean useStdev) {
        long length = 4097;
        float[] input = deterministicData(length, (biased ? 1 : 0) * 2 + (useStdev ? 1 : 0) + 500_000_001L);
        Supplier<SameDiff> factory = () -> {
            SameDiff sd = SameDiff.create();
            SDVariable x = sd.placeHolder("input", DataType.FLOAT, length);
            if (useStdev) {
                sd.standardDeviation("out", x, !biased, 0);
            } else {
                sd.variance("out", x, !biased, 0);
            }
            return sd;
        };
        Map<String, INDArray> placeholders = new LinkedHashMap<>();
        placeholders.put("input", Nd4j.createFromArray(input));
        try {
            // expectIsland=true: VARIANCE / STANDARD_DEVIATION route through
            // reduceProgramOf's momentsVarianceProgram (KernelTemplates.h), one MOMENTS
            // pass over the same (count, mean, M2) online association native's
            // SummaryStatsReduce::update() folds -- admitStreamedReduce's comment there
            // is explicit that "there is no separate two-pass expansion left to diverge
            // from native's association, so these two rows need no exclusion here any
            // more." The old two-pass rejection this test used to exercise no longer
            // exists, so the row now admits and compiles into a Triton island like any
            // other REDUCTION row (TRITON_INCLUDE_TYPES above already lists REDUCTION).
            // A regression here would mean either admission started rejecting again (and
            // the row silently fell back to native, masking a real compiled-lane bug) or
            // the compiled MOMENTS fold's raw bits stopped matching native's Welford
            // association for this FLOAT input.
            assertTritonMatchesNativeFloat("variance/stdev", factory, placeholders, true);
        } finally {
            placeholders.get("input").close();
        }
    }

    // A multi-block GRID case that saturates the grid cap: summaryStatsKernelBlock()
    // (ReduceBlock.cpp) sets threads=SD_CUDA_BLOCK_SIZE=256 and maxBlocks=256, so
    // resolveReduceBlock already gives the 4097 case above order.blocks=17 (ceil(4097/256))
    // -- gridPass's per-block-then-merge-blocks association is not new coverage by itself.
    // 300001 instead drives ceil(300001/256)=1173 past the 256-block cap, so block.blocks
    // saturates at exactly maxBlocks=256: every block folds several grid-stride rounds
    // before the blocks merge, the same regime native's actual capped grid runs at for a
    // reduction this large, which the 4097 case's far-from-the-cap grid does not exercise.
    @ParameterizedTest(name = "variance_multiblock_biased{0}_corrected{1}")
    @MethodSource("varianceFlags")
    @DisplayName("reduce_variance / reduce_stdev admit the Triton lane across a multi-block GRID")
    public void testVarianceStdevMultiBlockAdmitsIslandAndCorrect(boolean biased, boolean useStdev) {
        long length = 300001;
        float[] input = deterministicData(length, (biased ? 1 : 0) * 2 + (useStdev ? 1 : 0) + 500_000_101L);
        Supplier<SameDiff> factory = () -> {
            SameDiff sd = SameDiff.create();
            SDVariable x = sd.placeHolder("input", DataType.FLOAT, length);
            if (useStdev) {
                sd.standardDeviation("out", x, !biased, 0);
            } else {
                sd.variance("out", x, !biased, 0);
            }
            return sd;
        };
        Map<String, INDArray> placeholders = new LinkedHashMap<>();
        placeholders.put("input", Nd4j.createFromArray(input));
        try {
            assertTritonMatchesNativeFloat("variance/stdev multi-block", factory, placeholders, true);
        } finally {
            placeholders.get("input").close();
        }
    }

    static Stream<Arguments> varianceFlags() {
        return Stream.of(
                Arguments.of(false, false),
                Arguments.of(true, false),
                Arguments.of(false, true),
                Arguments.of(true, true));
    }

    // ───────────────────────── Test E: argmax/argmin NaN edge ─────────────────────────

    // The 65537/131073/300001 lengths put NaN-edge coverage on the actual
    // all-axes GRID path (reduceKernelBlock's maxBlocks=512 grid, ReduceLaunch::GRID,
    // resolveReduceBlock): NativeOpExecutioner_indexreduce.cu's execIndexReduceScalar
    // launches via getReduceDims(xLength) exactly like the value-reduce scalar path
    // (same function, no monoid branch), so a length this large spans multiple
    // blocks natively. KernelTemplates.h line ~1113 routes every index-monoid pass
    // through streamedPass (order.blocks ignored, one logical level) rather than
    // gridPass (the two-level block-then-merge-blocks structure value monoids use
    // there), specifically because IndexMax/IndexMin's merge (ops.h DECLARE_INDEX_REDUCE_OP:
    // opOutput.value > old.value || (opOutput.value == old.value && opOutput.index < old.index),
    // mirrored by tokenPick's first-NaN-wins comparator of ADR-0182: a candidate replaces the
    // kept pair only when the kept value is not NaN and the candidate is NaN or strictly beats
    // it) is a true total order over (NaN-first, value, -index): grouping-invariant,
    // so any legal fold tree — single-level or two-level block-then-merge — must produce
    // the identical (value, index) pair. 257 straddles the reduceKernelBlock tier edge
    // (129:256 tier) while still being a single-block (BLOCK-launch) slice at this count;
    // the three large lengths are genuinely multi-block GRID slices.
    @ParameterizedTest(name = "{0}_nanAt_{1}")
    @MethodSource("nanEdgeCases")
    @DisplayName("argmax/argmin: NaN at the first/last/middle/every position agrees with native")
    public void testArgmaxArgminNaNEdge(RowOp op, String where, long length) {
        float[] input = deterministicData(length, op.ordinal() * 900_001L + length + where.hashCode());
        int n = (int) length;
        switch (where) {
            case "first": input[0] = Float.NaN; break;
            case "last": input[n - 1] = Float.NaN; break;
            case "middle": input[n / 2] = Float.NaN; break;
            case "all": Arrays.fill(input, Float.NaN); break;
            default: throw new IllegalArgumentException(where);
        }
        Supplier<SameDiff> factory = () -> {
            SameDiff sd = SameDiff.create();
            SDVariable x = sd.placeHolder("input", DataType.FLOAT, length);
            apply(op, x, false, 0);
            return sd;
        };
        Map<String, INDArray> placeholders = new LinkedHashMap<>();
        placeholders.put("input", Nd4j.createFromArray(input));
        try {
            assertTritonMatchesNativeLong(op + " nanAt " + where, factory, placeholders, true);
        } finally {
            placeholders.get("input").close();
        }
    }

    static Stream<Arguments> nanEdgeCases() {
        List<Arguments> args = new ArrayList<>();
        for (RowOp op : new RowOp[] {RowOp.ARGMAX, RowOp.ARGMIN}) {
            for (String where : new String[] {"first", "last", "middle", "all"}) {
                for (long length : new long[] {31, 256, 4097, 257, 65537, 131073, 300001}) {
                    args.add(Arguments.of(op, where, length));
                }
            }
        }
        return args.stream();
    }

    // ───────────────────────── Test F: argmax/argmin ties ─────────────────────────

    // Proves the grouping-invariance argument in Test E's header comment, rather than
    // asserting it from code reading alone: every position in {0, length/3, length/2,
    // length-1} (deduplicated) carries the SAME extreme value, so only the tie-break
    // ("equal at a smaller position") can decide the winner. If streamedPass's
    // single-level fold ever disagreed with native's actual multi-block GRID merge
    // about which tied position wins, this is exactly the case that would show it —
    // a plain max/min sweep over distinct random values never exercises the tie-break
    // arm at all (Test A's gridCases), so it could pass while this still fails.
    @ParameterizedTest(name = "{0}_ties_L{1}")
    @MethodSource("tieCases")
    @DisplayName("argmax/argmin: multiple tied extreme positions resolve to the lowest index, matching native")
    public void testArgmaxArgminTies(RowOp op, long length) {
        int n = (int) length;
        float[] input = deterministicData(length, op.ordinal() * 1_900_001L + length);
        float extreme = op == RowOp.ARGMAX ? 1000f : -1000f;
        Set<Integer> tiedPositions = new LinkedHashSet<>(
                Arrays.asList(0, n / 3, n / 2, Math.max(0, n - 1)));
        for (int pos : tiedPositions) input[pos] = extreme;
        Supplier<SameDiff> factory = () -> {
            SameDiff sd = SameDiff.create();
            SDVariable x = sd.placeHolder("input", DataType.FLOAT, length);
            apply(op, x, false, 0);
            return sd;
        };
        Map<String, INDArray> placeholders = new LinkedHashMap<>();
        placeholders.put("input", Nd4j.createFromArray(input));
        try {
            assertTritonMatchesNativeLong(op + " ties", factory, placeholders, true);
        } finally {
            placeholders.get("input").close();
        }
    }

    static Stream<Arguments> tieCases() {
        List<Arguments> args = new ArrayList<>();
        for (RowOp op : new RowOp[] {RowOp.ARGMAX, RowOp.ARGMIN}) {
            for (long length : new long[] {31, 256, 257, 4097, 65537, 131073, 300001}) {
                args.add(Arguments.of(op, length));
            }
        }
        return args.stream();
    }

    // ───────────────────────── shared harness ─────────────────────────

    /** Float-output variant (every row but argmax/argmin): native SLOT_BY_SLOT reference vs
     *  TRITON-mode raw bits, replayed {@link #TRITON_STEPS} times. See
     *  {@code DspNormalizationBitExactTest#assertTritonMatchesNative} for the pattern this
     *  mirrors. */
    private void assertTritonMatchesNativeFloat(String label, Supplier<SameDiff> factory,
            Map<String, INDArray> placeholders, boolean expectIsland) {
        assumeTrue(Nd4j.backends().isCudaAvailable(), "raw-bit parity targets native CUDA — skipping without CUDA");
        assumeTrue(Nd4j.getNativeOps().isTritonAvailable(), "Triton unavailable — skipping");

        float[] reference;
        try (SameDiff nativeGraph = factory.get()) {
            nativeGraph.setGraphExecutionMode(GraphExecutionMode.SLOT_BY_SLOT);
            reference = nativeGraph.output(placeholders, "out").get("out").dup().data().asFloat();
        }

        Environment env = Nd4j.getEnvironment();
        boolean compileAllBefore = env.tritonCompileAll();
        boolean alwaysCompileBefore = env.tritonAlwaysCompile();
        String includeBefore = env.tritonIncludeTypes();
        try {
            env.setTritonCompileAll(true);
            env.setTritonAlwaysCompile(true);
            env.setTritonIncludeTypes(TRITON_INCLUDE_TYPES);
            try (SameDiff tritonGraph = factory.get()) {
                tritonGraph.setGraphExecutionMode(GraphExecutionMode.TRITON);
                for (int step = 0; step < TRITON_STEPS; step++) {
                    float[] actual = tritonGraph.output(placeholders, "out").get("out").dup().data().asFloat();
                    assertRawBitsEqual(label, step, reference, actual);
                }
                assertIslandExpectation(label, tritonGraph, expectIsland);
            }
        } finally {
            env.setTritonCompileAll(compileAllBefore);
            env.setTritonAlwaysCompile(alwaysCompileBefore);
            env.setTritonIncludeTypes(includeBefore);
        }
    }

    /** Long-output variant (argmax/argmin): the index is an exact integer, so the "raw bit"
     *  compare is a direct {@code long ==}. */
    private void assertTritonMatchesNativeLong(String label, Supplier<SameDiff> factory,
            Map<String, INDArray> placeholders, boolean expectIsland) {
        assumeTrue(Nd4j.backends().isCudaAvailable(), "raw-bit parity targets native CUDA — skipping without CUDA");
        assumeTrue(Nd4j.getNativeOps().isTritonAvailable(), "Triton unavailable — skipping");

        long[] reference;
        try (SameDiff nativeGraph = factory.get()) {
            nativeGraph.setGraphExecutionMode(GraphExecutionMode.SLOT_BY_SLOT);
            reference = nativeGraph.output(placeholders, "out").get("out").dup().data().asLong();
        }

        Environment env = Nd4j.getEnvironment();
        boolean compileAllBefore = env.tritonCompileAll();
        boolean alwaysCompileBefore = env.tritonAlwaysCompile();
        String includeBefore = env.tritonIncludeTypes();
        try {
            env.setTritonCompileAll(true);
            env.setTritonAlwaysCompile(true);
            env.setTritonIncludeTypes(TRITON_INCLUDE_TYPES);
            try (SameDiff tritonGraph = factory.get()) {
                tritonGraph.setGraphExecutionMode(GraphExecutionMode.TRITON);
                for (int step = 0; step < TRITON_STEPS; step++) {
                    long[] actual = tritonGraph.output(placeholders, "out").get("out").dup().data().asLong();
                    assertEquals(reference.length, actual.length, label + " output length");
                    for (int i = 0; i < reference.length; i++) {
                        assertEquals(reference[i], actual[i], String.format(
                                "%s step %d index %d: native=%d triton=%d", label, step, i, reference[i], actual[i]));
                    }
                }
                assertIslandExpectation(label, tritonGraph, expectIsland);
            }
        } finally {
            env.setTritonCompileAll(compileAllBefore);
            env.setTritonAlwaysCompile(alwaysCompileBefore);
            env.setTritonIncludeTypes(includeBefore);
        }
    }

    private static void assertIslandExpectation(String label, SameDiff tritonGraph, boolean expectIsland) {
        int islands = 0;
        DspDebugger.PlanReport report = DspDebugger.attach(tritonGraph).analyzePlan();
        for (int seg = 0; seg < report.numSegments; seg++) {
            islands += DspPlanAssertions.getSegmentIslandUnitCount(tritonGraph, seg);
        }
        if (expectIsland) {
            assertTrue(islands > 0,
                    label + ": no Triton island compiled across " + report.numSegments
                            + " segment(s), so the raw-bit comparison exercised native only");
        } else {
            assertEquals(0, islands,
                    label + ": expected this row to decline the Triton lane and stay native");
        }
    }

    private static void assertRawBitsEqual(String label, int step, float[] expected, float[] actual) {
        assertEquals(expected.length, actual.length, label + " output length");
        List<Integer> mismatches = new ArrayList<>();
        int maxUlp = 0;
        for (int i = 0; i < expected.length; i++) {
            int e = Float.floatToRawIntBits(expected[i]);
            int a = Float.floatToRawIntBits(actual[i]);
            if (e != a) {
                mismatches.add(i);
                maxUlp = Math.max(maxUlp, Math.abs(e - a));
            }
        }
        if (mismatches.isEmpty()) return;
        StringBuilder shown = new StringBuilder();
        for (int p = 0; p < Math.min(6, mismatches.size()); p++) {
            int i = mismatches.get(p);
            shown.append(String.format(" [i=%d native=0x%08x triton=0x%08x]", i,
                    Float.floatToRawIntBits(expected[i]), Float.floatToRawIntBits(actual[i])));
        }
        assertEquals(0, mismatches.size(), String.format("%s step %d: %d/%d elements differ (max %d ulp)%s",
                label, step, mismatches.size(), expected.length, maxUlp, shown));
    }
}
