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
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.diagnostics.DspDiagnostics;
import org.nd4j.autodiff.samediff.execution.DspHandle;
import org.nd4j.autodiff.samediff.execution.GraphExecutionMode;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.api.ops.impl.summarystats.StandardDeviation;
import org.nd4j.linalg.api.ops.impl.summarystats.Variance;
import org.nd4j.linalg.factory.Nd4j;

import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Random;
import java.util.regex.Matcher;
import java.util.regex.Pattern;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assertions.fail;

/**
 * Bit-exact parity gate for the shared {@code ReduceMonoid::MOMENTS} reduce monoid
 * (ReduceContract.h/.cpp's {@code momentsUpdateMean}/{@code momentsUpdateM2}/
 * {@code momentsFinalize}, KernelTemplates.h's {@code momentsPassGraphs}/
 * {@code passGraphsPerSlotOf}/{@code admitPasses}) that now backs every variance/stdev
 * row on the shared KernelSpec compiled lane:
 * <ul>
 *   <li>the declarable {@code reduce_variance} / {@code reduce_stdev} rows
 *       (KernelSpecPilots.cpp, {@code ReduceExpansion::VARIANCE}/{@code STANDARD_DEVIATION},
 *       biasCorrected parsed from {@code bArgs[1]} when any bArg is present, else from
 *       {@code tArgs[1]} as a fallback -- both exercised here as separate paths);</li>
 *   <li>the legacy {@code summarystats} {@code "var"}/{@code "std"} rows
 *       (KernelSpecOpTable.cpp, native classes {@code SummaryStatsVariance}/
 *       {@code SummaryStatsStandardDeviation}, biasCorrected parsed from {@code iArgs[0]} --
 *       built automatically by {@code DynamicShapePlanCompiler} from
 *       {@code Variance#isBiasCorrected()} whenever a {@code sd.variance}/
 *       {@code sd.standardDeviation} graph is compiled, never from eager execution, which
 *       special-cases {@code instanceof Variance} and calls
 *       {@code execSummaryStatsScalar/Tad} directly).</li>
 * </ul>
 *
 * <p>Without the MOMENTS monoid, the compiled lane's variance/stdev slot would need a
 * naive two-pass (mean, then mean-of-squared-deviation) {@code varianceProgram}, which
 * rounds differently than native's actual online Welford association
 * ({@code SummaryStatsReduce::update()} / {@code SummaryStatsData}). MOMENTS is instead a
 * literal, line-for-line port of that native update/finalize math (see ReduceContract.h's doc
 * comment on {@code ReduceMonoid::MOMENTS} and ReduceContract.cpp's
 * {@code momentsFinalize}), so this test's oracle is never a two-pass formula and
 * never a hand-derived closed form -- it is always genuinely independent eager native
 * execution ({@code INDArray.var}/{@code .std} or {@code Nd4j.exec} on a raw
 * {@code DynamicCustomOp}), which never touches ReduceContract.cpp/KernelTemplates.h at
 * all, compared bit-for-bit against the SAME op compiled and REPLAYED through the shared
 * KernelSpec lane under {@link GraphExecutionMode#AUTO} (DSP's own lifecycle, never a
 * forced non-AUTO mode -- see AGENTS.md's banned-GraphExecutionMode-hardcoding rule).
 *
 * <p>"Bit-exact" here means: every element is widened to {@code DOUBLE} (a lossless
 * widening for FLOAT/HALF/BFLOAT16 -- every value representable in a narrower IEEE-754-ish
 * storage type has an exact double representation) and compared via
 * {@code Double.doubleToRawLongBits}, except that NaN is compared by
 * {@code Double.isNaN} on both sides rather than raw bits, because {@code momentsFinalize}
 * builds every NaN from an actual {@code 0.0 / 0.0} rather than a literal constant (its own
 * doc comment explains why), and this test cares that both sides produce "the IEEE NaN this
 * division produces", not that they share one specific NaN payload.
 *
 * <p>Pattern mirrors {@code TritonReduceRawBitParityTest} (same package): eager/oracle vs.
 * compiled-and-replayed candidate. Reaching {@code PlanPhase.REPLAYING} is deliberately NOT
 * used as the compilation proof here: a slot-by-slot native run also reaches REPLAYING under
 * {@link GraphExecutionMode#AUTO} and is trivially bit-exact (it just runs the native op), so
 * that alone would make a silent native fallback a false pass. Instead {@link
 * #assertCompiledOnExpectedBackend} asserts, per {@link DspHandle}, that every segment sealed
 * onto the backend expected for the artifact under test (CPU-MLIR for nd4j-native, one of
 * NVRTC/PTX/Triton for CUDA) and that {@link DspDiagnostics#getJsonReport()} recorded zero
 * {@code FALLBACK} category events across the whole run.
 */
@Slf4j
@Tag("dsp")
public class MomentsVarianceStdevBitParityTest {

    /** Replayed this many times per case so a replay-stale/pointer-instability regression
     *  in the MOMENTS slots (3 coupled {count, mean, M2} buffers per
     *  KernelTemplates.h's momentsPassGraphs()) cannot hide behind a single first-pass
     *  execution. */
    private static final int REPLAY_STEPS = 3;

    /** reduceVariance.cpp/reduceStDev.cpp's DECLARE_TYPES admits {@code DataType::ANY} on
     *  input (ALL_FLOATS-only on output) -- native accumulates n/mean/M2 in double inside
     *  {@code SummaryStatsData} regardless of the input storage type, so integer and bool
     *  inputs are exact, not lossy, once promoted. This suite matches that admission instead
     *  of silently narrowing dtype coverage to floats; see the KernelSpecPilots.cpp widening
     *  of the reduce_variance/reduce_stdev rows' {@code .dtypes(...)} that this test guards. */
    private static final DataType[] DTYPES = {
            DataType.FLOAT, DataType.DOUBLE, DataType.HALF, DataType.BFLOAT16,
            DataType.INT32, DataType.INT64, DataType.UINT8, DataType.BOOL
    };

    /** Non-finite probes and the near-constant tiny-M2 rounding stress case both require
     *  values integer/bool storage cannot represent (Infinity, or a sub-integer fractional
     *  perturbation), so those two sweeps stay restricted to floating-point dtypes. */
    private static final DataType[] FP_DTYPES = {DataType.FLOAT, DataType.DOUBLE, DataType.HALF, DataType.BFLOAT16};

    /** The three native biasCorrected-parsing paths confirmed by direct source reading of
     *  impl/ReduceContract.cpp (~line 500-564):
     *  LEGACY_IARG0: legacyStats branch, biasCorrected = iArgs[0] &gt; 0 (built by
     *    DynamicShapePlanCompiler from Variance#isBiasCorrected(), never from iArgs the
     *    test writes itself -- there is no Java entry point that writes iArgs[0] directly).
     *  DECLARABLE_BARG1: biasCorrected = bArgs[1] when any bArg is present (bArgs[0] is
     *    keepDims).
     *  DECLARABLE_TARG1: biasCorrected = tArgs[1] when NO bArg is present at all and
     *    tArgs.length &gt;= 2 (tArgs[0] is keepDims) -- the fallback path, only reachable by
     *    constructing the raw op without ever calling addBArgument. */
    enum ParsePath { LEGACY_IARG0, DECLARABLE_BARG1, DECLARABLE_TARG1 }

    private static final class ShapeAxes {
        final String label;
        final long[] shape;
        final long[] axes; // empty == full/all-axes reduction

        ShapeAxes(String label, long[] shape, long[] axes) {
            this.label = label;
            this.shape = shape;
            this.axes = axes;
        }
    }

    private static List<ShapeAxes> shapeAxesConfigs() {
        List<ShapeAxes> configs = new ArrayList<>();
        // rank 2
        long[] s2 = {5, 7};
        configs.add(new ShapeAxes("r2_all", s2, new long[]{}));
        configs.add(new ShapeAxes("r2_ax0", s2, new long[]{0}));
        configs.add(new ShapeAxes("r2_ax1", s2, new long[]{1}));
        // rank 3
        long[] s3 = {3, 4, 5};
        configs.add(new ShapeAxes("r3_all", s3, new long[]{}));
        configs.add(new ShapeAxes("r3_ax0", s3, new long[]{0}));
        configs.add(new ShapeAxes("r3_ax1", s3, new long[]{1}));
        configs.add(new ShapeAxes("r3_ax2", s3, new long[]{2}));
        configs.add(new ShapeAxes("r3_ax02", s3, new long[]{0, 2}));
        // rank 4
        long[] s4 = {2, 3, 4, 5};
        configs.add(new ShapeAxes("r4_all", s4, new long[]{}));
        configs.add(new ShapeAxes("r4_ax0", s4, new long[]{0}));
        configs.add(new ShapeAxes("r4_ax1", s4, new long[]{1}));
        configs.add(new ShapeAxes("r4_ax2", s4, new long[]{2}));
        configs.add(new ShapeAxes("r4_ax3", s4, new long[]{3}));
        configs.add(new ShapeAxes("r4_ax13", s4, new long[]{1, 3}));
        configs.add(new ShapeAxes("r4_ax012", s4, new long[]{0, 1, 2}));
        return configs;
    }

    static Stream<Arguments> generalSweep() {
        List<Arguments> args = new ArrayList<>();
        for (ShapeAxes sa : shapeAxesConfigs()) {
            for (DataType dt : DTYPES) {
                for (ParsePath path : ParsePath.values()) {
                    for (boolean useStdev : new boolean[]{false, true}) {
                        for (boolean biasCorrected : new boolean[]{false, true}) {
                            args.add(Arguments.of(sa.label, sa.shape, sa.axes, dt, path, useStdev, biasCorrected));
                        }
                    }
                }
            }
        }
        return args.stream();
    }

    @ParameterizedTest(name = "{0}_dtype{3}_path{4}_stdev{5}_biased{6}")
    @MethodSource("generalSweep")
    @DisplayName("MOMENTS: reduce_variance/reduce_stdev + legacy var/std match eager native bit-exact")
    public void testMomentsGeneralSweep(String label, long[] shape, long[] axes, DataType dtype,
            ParsePath path, boolean useStdev, boolean biasCorrected) {
        long seed = label.hashCode() * 1_000_003L + dtype.ordinal() * 97L + path.ordinal() * 13L
                + (useStdev ? 2 : 0) + (biasCorrected ? 1 : 0);
        INDArray input = buildInput(shape, dtype, seed);
        INDArray oracle = eagerOracle(input, useStdev, biasCorrected, axes);
        try {
            try (SameDiff sd = SameDiff.create()) {
                SDVariable x = sd.placeHolder("input", dtype, shape);
                SDVariable out = buildCandidate(sd, x, path, useStdev, biasCorrected, false, axes);
                String outName = out.name();
                Map<String, INDArray> placeholders = new LinkedHashMap<>();
                placeholders.put("input", input);
                sd.setGraphExecutionMode(GraphExecutionMode.AUTO);
                beginDiagnostics();
                try (Pin pin = pinCpuMlirIfHost(sd, label)) {
                    for (int step = 0; step < REPLAY_STEPS; step++) {
                        INDArray actual = sd.output(placeholders, outName).get(outName);
                        assertBitExact(label + " dtype=" + dtype + " path=" + path + " stdev=" + useStdev
                                + " biased=" + biasCorrected + " step=" + step, oracle, actual);
                    }
                    assertCompiledOnExpectedBackend(sd, label + " dtype=" + dtype + " path=" + path
                            + " stdev=" + useStdev + " biased=" + biasCorrected);
                }
            }
        } finally {
            input.close();
            oracle.close();
        }
    }

    // ───────────────────────── keepDims (squeeze-before-compare) ─────────────────────────

    static Stream<Arguments> keepDimsSweep() {
        List<Arguments> args = new ArrayList<>();
        for (DataType dt : DTYPES) {
            for (ParsePath path : ParsePath.values()) {
                for (boolean useStdev : new boolean[]{false, true}) {
                    for (boolean biasCorrected : new boolean[]{false, true}) {
                        args.add(Arguments.of(dt, path, useStdev, biasCorrected));
                    }
                }
            }
        }
        return args.stream();
    }

    @ParameterizedTest(name = "dtype{0}_path{1}_stdev{2}_biased{3}")
    @MethodSource("keepDimsSweep")
    @DisplayName("MOMENTS: keepDims=true squeezes to the same bit-exact values as keepDims=false")
    public void testMomentsKeepDims(DataType dtype, ParsePath path, boolean useStdev, boolean biasCorrected) {
        long[] shape = {3, 4, 5};
        long[] axes = {0, 2};
        long seed = 777_001L + dtype.ordinal() * 31L + path.ordinal() * 7L + (useStdev ? 2 : 0) + (biasCorrected ? 1 : 0);
        INDArray input = buildInput(shape, dtype, seed);
        INDArray oracle = eagerOracle(input, useStdev, biasCorrected, axes); // keepDims=false
        try {
            try (SameDiff sd = SameDiff.create()) {
                SDVariable x = sd.placeHolder("input", dtype, shape);
                SDVariable out = buildCandidate(sd, x, path, useStdev, biasCorrected, true, axes);
                String outName = out.name();
                Map<String, INDArray> placeholders = new LinkedHashMap<>();
                placeholders.put("input", input);
                sd.setGraphExecutionMode(GraphExecutionMode.AUTO);
                beginDiagnostics();
                try (Pin pin = pinCpuMlirIfHost(sd, "dtype=" + dtype + " path=" + path + " keepDims")) {
                    for (int step = 0; step < REPLAY_STEPS; step++) {
                        INDArray actual = sd.output(placeholders, outName).get(outName);
                        assertEquals(oracle.length(), actual.length(),
                                "dtype=" + dtype + " path=" + path + ": keepDims=true element count must match keepDims=false");
                        INDArray squeezed = actual.reshape(oracle.shape());
                        assertBitExact("dtype=" + dtype + " path=" + path + " stdev=" + useStdev
                                + " biased=" + biasCorrected + " keepDims step=" + step, oracle, squeezed);
                    }
                    assertCompiledOnExpectedBackend(sd, "dtype=" + dtype + " path=" + path
                            + " stdev=" + useStdev + " biased=" + biasCorrected + " keepDims");
                }
            }
        } finally {
            input.close();
            oracle.close();
        }
    }

    // ───────────────────────── n == 0 (empty reduced axis) -> NaN ─────────────────────────

    static Stream<Arguments> edgeCaseSweep() {
        List<Arguments> args = new ArrayList<>();
        for (DataType dt : DTYPES) {
            for (ParsePath path : ParsePath.values()) {
                for (boolean useStdev : new boolean[]{false, true}) {
                    for (boolean biasCorrected : new boolean[]{false, true}) {
                        args.add(Arguments.of(dt, path, useStdev, biasCorrected));
                    }
                }
            }
        }
        return args.stream();
    }

    @ParameterizedTest(name = "dtype{0}_path{1}_stdev{2}_biased{3}")
    @MethodSource("edgeCaseSweep")
    @DisplayName("MOMENTS: n==0 (empty reduced axis) is NaN, bit-exact against eager native")
    public void testMomentsEmptyAxisIsNaN(DataType dtype, ParsePath path, boolean useStdev, boolean biasCorrected) {
        long[] shape = {0, 4};
        long[] axes = {0};
        INDArray input = Nd4j.create(dtype, shape);
        INDArray oracle = eagerOracle(input, useStdev, biasCorrected, axes);
        try {
            assertEquals(4, oracle.length(), "n==0 case must still produce a non-empty output (one NaN per slot)");
            for (long v : new long[]{0, 1, 2, 3}) {
                assertTrue(Double.isNaN(oracle.getDouble(v)), "oracle itself must be NaN for an empty reduced axis");
            }
            try (SameDiff sd = SameDiff.create()) {
                SDVariable x = sd.placeHolder("input", dtype, shape);
                SDVariable out = buildCandidate(sd, x, path, useStdev, biasCorrected, false, axes);
                String outName = out.name();
                Map<String, INDArray> placeholders = new LinkedHashMap<>();
                placeholders.put("input", input);
                sd.setGraphExecutionMode(GraphExecutionMode.AUTO);
                beginDiagnostics();
                try (Pin pin = pinCpuMlirIfHost(sd, "dtype=" + dtype + " path=" + path + " n=0")) {
                    for (int step = 0; step < REPLAY_STEPS; step++) {
                        INDArray actual = sd.output(placeholders, outName).get(outName);
                        assertBitExact("dtype=" + dtype + " path=" + path + " stdev=" + useStdev
                                + " biased=" + biasCorrected + " n=0 step=" + step, oracle, actual);
                    }
                    assertCompiledOnExpectedBackend(sd, "dtype=" + dtype + " path=" + path
                            + " stdev=" + useStdev + " biased=" + biasCorrected + " n=0");
                }
            }
        } finally {
            input.close();
            oracle.close();
        }
    }

    // ───────────────────────── n == 1 -> 0.0 (every biasCorrected value) ───────────────────

    @ParameterizedTest(name = "dtype{0}_path{1}_stdev{2}_biased{3}")
    @MethodSource("edgeCaseSweep")
    @DisplayName("MOMENTS: n==1 is the literal 0.0 regardless of biasCorrected, bit-exact")
    public void testMomentsSingleElementIsZero(DataType dtype, ParsePath path, boolean useStdev, boolean biasCorrected) {
        long[] shape = {1, 4};
        long[] axes = {0};
        INDArray input = buildInput(shape, dtype, 555_001L + dtype.ordinal());
        INDArray oracle = eagerOracle(input, useStdev, biasCorrected, axes);
        try {
            for (long v : new long[]{0, 1, 2, 3}) {
                assertEquals(0.0, oracle.getDouble(v), "oracle itself must be exactly 0.0 for n==1");
            }
            try (SameDiff sd = SameDiff.create()) {
                SDVariable x = sd.placeHolder("input", dtype, shape);
                SDVariable out = buildCandidate(sd, x, path, useStdev, biasCorrected, false, axes);
                String outName = out.name();
                Map<String, INDArray> placeholders = new LinkedHashMap<>();
                placeholders.put("input", input);
                sd.setGraphExecutionMode(GraphExecutionMode.AUTO);
                beginDiagnostics();
                try (Pin pin = pinCpuMlirIfHost(sd, "dtype=" + dtype + " path=" + path + " n=1")) {
                    for (int step = 0; step < REPLAY_STEPS; step++) {
                        INDArray actual = sd.output(placeholders, outName).get(outName);
                        assertBitExact("dtype=" + dtype + " path=" + path + " stdev=" + useStdev
                                + " biased=" + biasCorrected + " n=1 step=" + step, oracle, actual);
                    }
                    assertCompiledOnExpectedBackend(sd, "dtype=" + dtype + " path=" + path
                            + " stdev=" + useStdev + " biased=" + biasCorrected + " n=1");
                }
            }
        } finally {
            input.close();
            oracle.close();
        }
    }

    // ───────────────────────── non-finite element -> NaN regardless of position ───────────

    static Stream<Arguments> nonFiniteSweep() {
        List<Arguments> args = new ArrayList<>();
        for (DataType dt : FP_DTYPES) {
            for (ParsePath path : ParsePath.values()) {
                for (boolean useStdev : new boolean[]{false, true}) {
                    for (boolean biasCorrected : new boolean[]{false, true}) {
                        for (String where : new String[]{"first", "middle", "last"}) {
                            args.add(Arguments.of(dt, path, useStdev, biasCorrected, where));
                        }
                    }
                }
            }
        }
        return args.stream();
    }

    @ParameterizedTest(name = "dtype{0}_path{1}_stdev{2}_biased{3}_at{4}")
    @MethodSource("nonFiniteSweep")
    @DisplayName("MOMENTS: a non-finite element anywhere in the reduced axis makes the mean "
            + "non-finite, forcing NaN regardless of biasCorrected/position")
    public void testMomentsNonFiniteIsNaN(DataType dtype, ParsePath path, boolean useStdev,
            boolean biasCorrected, String where) {
        long[] shape = {7};
        long[] axes = {}; // full reduce
        INDArray input = buildInput(shape, dtype, 333_001L + dtype.ordinal() + where.hashCode());
        int idx = "first".equals(where) ? 0 : "last".equals(where) ? 6 : 3;
        input.putScalar(idx, Double.POSITIVE_INFINITY);
        INDArray oracle = eagerOracle(input, useStdev, biasCorrected, axes);
        try {
            assertTrue(Double.isNaN(oracle.getDouble(0)), "oracle itself must be NaN with a non-finite element");
            try (SameDiff sd = SameDiff.create()) {
                SDVariable x = sd.placeHolder("input", dtype, shape);
                SDVariable out = buildCandidate(sd, x, path, useStdev, biasCorrected, false, axes);
                String outName = out.name();
                Map<String, INDArray> placeholders = new LinkedHashMap<>();
                placeholders.put("input", input);
                sd.setGraphExecutionMode(GraphExecutionMode.AUTO);
                beginDiagnostics();
                try (Pin pin = pinCpuMlirIfHost(sd, "dtype=" + dtype + " path=" + path + " at=" + where)) {
                    for (int step = 0; step < REPLAY_STEPS; step++) {
                        INDArray actual = sd.output(placeholders, outName).get(outName);
                        assertBitExact("dtype=" + dtype + " path=" + path + " stdev=" + useStdev
                                + " biased=" + biasCorrected + " at=" + where + " step=" + step, oracle, actual);
                    }
                    assertCompiledOnExpectedBackend(sd, "dtype=" + dtype + " path=" + path
                            + " stdev=" + useStdev + " biased=" + biasCorrected + " at=" + where);
                }
            }
        } finally {
            input.close();
            oracle.close();
        }
    }

    // ───────────── near-constant, large-magnitude data: tiny-M2 rounding stress ─────────────

    /** {@code SummaryStatsVariance::getValue} (libnd4j/include/ops/ops.h:2269-2278) casts
     *  {@code varianceBiasCorrected()} to storage precision and falls back to
     *  {@code variance()} if that rounds below {@code 0.0}. That branch is provably dead code,
     *  not a probabilistic one, so this test does not try to trigger it: {@code
     *  SummaryStatsReduce::update()}'s M2 merge (libnd4j/include/loops/summarystatsreduce.h,
     *  the {@code update()} method) is {@code M2 = x.M2 + y.M2 + delta*delta*x.n*y.n/n} -- a
     *  sum of three terms that are each non-negative by induction (x.M2/y.M2 &gt;= 0, base
     *  case M2 == 0 at n == 1; the delta^2 term is a square times positive counts over a
     *  positive divisor). By IEEE-754 monotonicity of addition/division over non-negative
     *  operands, M2 -- and therefore both {@code variance()} and {@code
     *  varianceBiasCorrected()} -- cannot go negative at ANY precision, in native OR in this
     *  MOMENTS port (a literal transcription of the same merge). {@code ret < 0} can never
     *  execute on either side.
     *
     *  <p>What this test DOES exercise: near-constant, large-magnitude data is the textbook
     *  case where the Chan/Welford merge accumulates heavy magnitude cancellation -- M2 ends
     *  up many orders of magnitude smaller than the squared terms summed to produce it, which
     *  is exactly the shape of input that would expose a reduction-order or rounding
     *  divergence between native's sequential online update and the compiled MOMENTS lane's
     *  merge order (tree-structured / parallel, per-output thread/block reduction). The
     *  assertion below is unconditional and hard: every replay must match the independent
     *  eager oracle bit-for-bit regardless of which internal path either side took. FP-only
     *  (see {@link #FP_DTYPES}): the sub-integer relative perturbation this data needs cannot
     *  be represented by the integer/bool dtypes this suite otherwise covers. */
    static Stream<Arguments> nearConstantSweep() {
        List<Arguments> args = new ArrayList<>();
        for (DataType dt : FP_DTYPES) {
            for (ParsePath path : ParsePath.values()) {
                args.add(Arguments.of(dt, path));
            }
        }
        return args.stream();
    }

    @ParameterizedTest(name = "dtype{0}_path{1}")
    @MethodSource("nearConstantSweep")
    @DisplayName("MOMENTS: near-constant large-magnitude data is bit-exact under maximal M2 cancellation")
    public void testMomentsNearConstantTinyM2RoundingStress(DataType dtype, ParsePath path) {
        long[] shape = {2049};
        long[] axes = {};
        int n = (int) shape[0];
        double[] data = new double[n];
        Random r = new Random(909_001L + dtype.ordinal() + path.ordinal());
        double base = 1.0e4;
        for (int i = 0; i < n; i++) {
            // Tiny relative perturbations around a large common offset: true variance is
            // minuscule relative to the squared magnitude of each term folded into M2, which
            // is exactly the texture that maximizes relative rounding error in the merge.
            data[i] = base + (r.nextDouble() - 0.5) * 1.0e-3;
        }
        INDArray input = Nd4j.createFromArray(data).reshape(shape).castTo(dtype);
        INDArray oracleBiased = eagerOracle(input, false, true, axes);
        try {
            try (SameDiff sd = SameDiff.create()) {
                SDVariable x = sd.placeHolder("input", dtype, shape);
                SDVariable out = buildCandidate(sd, x, path, false, true, false, axes);
                String outName = out.name();
                Map<String, INDArray> placeholders = new LinkedHashMap<>();
                placeholders.put("input", input);
                sd.setGraphExecutionMode(GraphExecutionMode.AUTO);
                beginDiagnostics();
                try (Pin pin = pinCpuMlirIfHost(sd, "dtype=" + dtype + " path=" + path + " near-constant")) {
                    for (int step = 0; step < REPLAY_STEPS; step++) {
                        INDArray actual = sd.output(placeholders, outName).get(outName);
                        assertBitExact("dtype=" + dtype + " path=" + path + " near-constant step=" + step, oracleBiased, actual);
                    }
                    assertCompiledOnExpectedBackend(sd, "dtype=" + dtype + " path=" + path + " near-constant");
                }
            }
        } finally {
            input.close();
            oracleBiased.close();
        }
    }

    // ───────────────────────── shared helpers ─────────────────────────

    private static INDArray buildInput(long[] shape, DataType dtype, long seed) {
        long total = 1;
        for (long d : shape) total *= d;
        double[] data = deterministicData(total, seed, dtype);
        return Nd4j.createFromArray(data).reshape(shape).castTo(dtype);
    }

    /** Generates deterministic data within dtype's representable range -- reduceVariance.cpp
     *  admits {@code DataType::ANY} on input, so this suite's integer/bool coverage needs
     *  values that survive a round trip through the real storage type without wrapping or
     *  truncating in a way that would make candidate and oracle disagree for reasons that have
     *  nothing to do with MOMENTS:
     *  <ul>
     *   <li>{@code BOOL}: {0.0, 1.0} only -- anything else is undefined under cast-to-bool.</li>
     *   <li>{@code UINT8}: whole numbers in [0, 255] -- unsigned, must stay non-negative.</li>
     *   <li>other integer types ({@code INT32}/{@code INT64}): whole numbers in
     *       [-1000, 1000] -- wide enough to exercise real variance at this suite's shapes.</li>
     *   <li>floating types: the original continuous spread in [-3, 3).</li>
     *  </ul>
     */
    private static double[] deterministicData(long length, long seed, DataType dtype) {
        Random r = new Random(seed);
        double[] out = new double[(int) length];
        for (int i = 0; i < out.length; i++) {
            if (dtype == DataType.BOOL) {
                out[i] = r.nextBoolean() ? 1.0 : 0.0;
            } else if (dtype == DataType.UINT8) {
                out[i] = r.nextInt(256);
            } else if (dtype == DataType.INT32 || dtype == DataType.INT64) {
                out[i] = r.nextInt(2001) - 1000;
            } else {
                out[i] = (r.nextDouble() * 6.0) - 3.0;
            }
        }
        return out;
    }

    /** The independent ground truth: plain eager INDArray execution. For LEGACY_IARG0 this is
     *  {@code NativeOpExecutioner.exec(ReduceOp)}'s {@code instanceof Variance} special case
     *  ({@code execSummaryStatsScalar/Tad} called directly with {@code isBiasCorrected()} --
     *  never iArgs); for the two DECLARABLE paths this is the same generic
     *  {@code reduce_variance}/{@code reduce_stdev} native op executed via {@code Nd4j.exec}
     *  with no SameDiff graph at all. Neither touches ReduceContract.cpp/KernelTemplates.h:
     *  DSP/KernelSpec only compiles ops that are part of a SameDiff graph executed under a
     *  non-SLOT_BY_SLOT GraphExecutionMode. The parsing path is therefore irrelevant to this
     *  oracle call -- it always just computes variance/stdev the one way eager execution knows
     *  how -- so the same helper serves all three {@link ParsePath} values. */
    private static INDArray eagerOracle(INDArray input, boolean useStdev, boolean biasCorrected, long[] axes) {
        if (input.dataType() == DataType.BOOL) {
            // BaseNDArray#var/#std call validateNumericalArray(), which unconditionally
            // rejects BOOL -- a deliberate Java-side convenience guard ("doesn't make sense
            // applied to boolean arrays") that is unrelated to native's actual contract:
            // reduceVariance.cpp/reduceStDev.cpp's DECLARE_TYPES admit DataType::ANY, and
            // summarystatsreduce.cpp's BUILD_DOUBLE_TEMPLATE(..., SD_COMMON_TYPES,
            // SD_FLOAT_TYPES) confirms the native kernel itself is instantiated for BOOL
            // input. Route around the Java convenience guard by calling the generic
            // declarable op directly -- exactly what it exists for -- instead of the
            // INDArray sugar method the other dtypes use.
            DynamicCustomOp.DynamicCustomOpsBuilder builder = DynamicCustomOp
                    .builder(useStdev ? "reduce_stdev" : "reduce_variance")
                    .addInputs(input)
                    .addBooleanArguments(false, biasCorrected); // bArgs[0]=keepDims(false), bArgs[1]=biasCorrected
            if (axes.length > 0) {
                builder.addIntegerArguments(axes);
            }
            return Nd4j.exec(builder.build())[0];
        }
        return useStdev ? input.std(biasCorrected, axes) : input.var(biasCorrected, axes);
    }

    /** Mirrors {@code Variance#calculateOutputDataTypes} (nd4j-api's actual policy for every
     *  {@code sd.variance}/{@code sd.standardDeviation} SDVariable, confirmed by direct
     *  reading of that method): FP input passes its own dtype straight through; any non-FP
     *  input (the integer/bool coverage this suite now includes, matching reduceVariance.cpp/
     *  reduceStDev.cpp's {@code DataType::ANY} input admission) promotes to the default
     *  floating point type, exactly like native's ALL_FLOATS-only output contract. The two raw
     *  {@code DynamicCustomOp} paths below have no SDVariable wrapper to inherit this from, so
     *  they must replicate it explicitly instead of just echoing the input dtype. */
    private static DataType varianceOutputDataType(DataType input) {
        return input.isFPType() ? input : Nd4j.defaultFloatingPointType();
    }

    /** Builds the op under test as a SameDiff graph node for the given {@link ParsePath}, so
     *  that executing the graph under a DSP-compiled {@link GraphExecutionMode} routes it
     *  through KernelSpec/ReduceContract exactly as production inference would.
     *
     *  <p>{@code sd.setOutputs(out.name())} mirrors the exact registration convention used by
     *  every raw-{@code DynamicCustomOp} test in this codebase (e.g.
     *  {@code DspOpenVinoAccuracyTest#testReduceVarianceBiasCorrectedViaBArgs},
     *  {@code LegacyReduceEmptyAxesContractTest#d7ReduceSumEmptyAxesStillReducesAll}) --
     *  without it the DSP plan compiler has no declared output to compile toward, which can
     *  make a passing eager comparison a false pass if DSP silently never engages.
     *
     *  <p>The two DECLARABLE cases must override {@code calculateOutputDataTypes} because
     *  {@code reduce_variance}/{@code reduce_stdev} have no SDVariable-level wrapper
     *  anywhere in nd4j-api (confirmed by {@code DspOpenVinoAccuracyTest}'s own "Test 16"
     *  comment block) -- raw construction must supply the FP-in/FP-out contract itself
     *  rather than inheriting it the way {@code sd.variance}/{@code sd.standardDeviation}
     *  do for the LEGACY_IARG0 path. */
    private static SDVariable buildCandidate(SameDiff sd, SDVariable x, ParsePath path, boolean useStdev,
            boolean biasCorrected, boolean keepDims, long[] axes) {
        SDVariable out;
        switch (path) {
            case LEGACY_IARG0:
                // Construct Variance / StandardDeviation directly rather than via sd.variance /
                // sd.standardDeviation so SDValidation.validateNumerical does not reject BOOL
                // before the graph is built (same pattern as KernelReduceBoolAndAggregateParityTest).
                out = useStdev
                        ? new StandardDeviation(sd, x, biasCorrected, keepDims, axes).outputVariable()
                        : new Variance(sd, x, biasCorrected, keepDims, axes).outputVariable();
                break;
            case DECLARABLE_BARG1: {
                DynamicCustomOp op = new DynamicCustomOp(useStdev ? "reduce_stdev" : "reduce_variance",
                        sd, new SDVariable[]{x}) {
                    @Override
                    public java.util.List<DataType> calculateOutputDataTypes(java.util.List<DataType> dataTypes) {
                        return java.util.Collections.singletonList(varianceOutputDataType(dataTypes.get(0)));
                    }
                };
                // bArgs.size() > 1 (keepDims, biasCorrected both present) is required for
                // reduceVariance.cpp to read biasCorrected from B_ARG(1) rather than falling
                // back to tArgs -- see DspOpenVinoAccuracyTest's bArgs-vs-tArgs precedence
                // regression test for the "exactly one bArg" case this path deliberately avoids.
                op.addBArgument(keepDims, biasCorrected);
                if (axes.length > 0) op.addIArgument(axes);
                out = op.outputVariable();
                break;
            }
            case DECLARABLE_TARG1: {
                DynamicCustomOp op = new DynamicCustomOp(useStdev ? "reduce_stdev" : "reduce_variance",
                        sd, new SDVariable[]{x}) {
                    @Override
                    public java.util.List<DataType> calculateOutputDataTypes(java.util.List<DataType> dataTypes) {
                        return java.util.Collections.singletonList(varianceOutputDataType(dataTypes.get(0)));
                    }
                };
                // bArgs completely empty (size == 0) is required for the tArgs fallback to
                // activate at all -- never call addBArgument on this path.
                op.addTArgument(keepDims ? 1.0 : 0.0, biasCorrected ? 1.0 : 0.0);
                if (axes.length > 0) op.addIArgument(axes);
                out = op.outputVariable();
                break;
            }
            default:
                throw new IllegalArgumentException(String.valueOf(path));
        }
        sd.setOutputs(out.name());
        return out;
    }

    /** Bit-exact compare: every element widened to DOUBLE (lossless for FLOAT/HALF/BFLOAT16)
     *  and compared via {@code Double.doubleToRawLongBits}, except NaN vs NaN (compared via
     *  {@code Double.isNaN} on both sides -- see the class doc comment for why). On mismatch,
     *  fails with the count of differing elements and the first differing index with both
     *  operands' exact values and raw bit patterns. */
    private static void assertBitExact(String label, INDArray expected, INDArray actual) {
        assertArrayEquals(expected.shape(), actual.shape(), label + ": shape mismatch");
        double[] e = expected.castTo(DataType.DOUBLE).dup().data().asDouble();
        double[] a = actual.castTo(DataType.DOUBLE).dup().data().asDouble();
        assertEquals(e.length, a.length, label + ": length mismatch");
        int mismatchCount = 0;
        String firstMismatch = null;
        for (int i = 0; i < e.length; i++) {
            boolean eNaN = Double.isNaN(e[i]);
            boolean aNaN = Double.isNaN(a[i]);
            boolean equal;
            if (eNaN || aNaN) {
                equal = eNaN == aNaN;
            } else {
                equal = Double.doubleToRawLongBits(e[i]) == Double.doubleToRawLongBits(a[i]);
            }
            if (!equal) {
                mismatchCount++;
                if (firstMismatch == null) {
                    firstMismatch = String.format(
                            "index %d: expected=%s (bits 0x%016x) actual=%s (bits 0x%016x)",
                            i, e[i], Double.doubleToRawLongBits(e[i]), a[i], Double.doubleToRawLongBits(a[i]));
                }
            }
        }
        if (mismatchCount > 0) {
            fail(label + ": " + mismatchCount + "/" + e.length + " elements differ bit-exact. First mismatch -- "
                    + firstMismatch);
        }
    }

    // ───────────────────────── compiled-backend + zero-FALLBACK proof ─────────────────────

    /** Matches a DSP_DIAG JSON event's category field exactly as serialized by
     *  {@code DspDiagnostics::categoryName()}/the event-printing loop in
     *  libnd4j/include/graph/impl/DspDiagnostics.cpp (the field is emitted as
     *  {@code "category": "<NAME>"}, space after the colon, confirmed by direct reading of
     *  that serialization code). */
    private static final Pattern FALLBACK_EVENT = Pattern.compile("\"category\":\\s*\"FALLBACK\"");

    /** Clears and arms DSP diagnostics so {@link #assertCompiledOnExpectedBackend} can prove,
     *  after execution, that the plan actually sealed onto a compiled backend and recorded
     *  zero FALLBACK events -- not merely that it reached {@code PlanPhase.REPLAYING}, which a
     *  trivially-bit-exact slot-by-slot native run also reaches on CPU. Call once per test
     *  case, after {@code setGraphExecutionMode(AUTO)} and before the first
     *  {@code sd.output(...)} call. */
    private interface Pin extends AutoCloseable {
        @Override
        void close();
    }

    /** On CPU, "MLIR CPU JIT" is an explicit-only backend that enters AUTO's candidate chain
     *  and bypasses the single-op profitability floor only when pinned before the first
     *  execution (matching LaneUnderTest.CPU_MLIR.pinBeforeFirstCompile). */
    private static Pin pinCpuMlirIfHost(SameDiff sd, String context) {
        LaneUnderTest.LanePin lanePin = Nd4j.backends().isCudaAvailable()
                ? LaneUnderTest.TRITON.pinOpsToBackend(sd, "Triton GPU", context)
                : Nd4j.getBackend().getClass().getSimpleName().contains("Vulkan")
                ? LaneUnderTest.VULKAN.pinBeforeFirstCompile(sd, context)
                : LaneUnderTest.CPU_MLIR.pinBeforeFirstCompile(sd, context);
        return lanePin::close;
    }

    private static void beginDiagnostics() {
        DspDiagnostics.clear();
        DspDiagnostics.setCategories(DspDiagnostics.COMPILE | DspDiagnostics.FALLBACK);
        DspDiagnostics.setLevel(DspDiagnostics.LEVEL_DETAILED);
    }

    /** Proves the reduce_variance/reduce_stdev (or legacy var/std) segment was actually
     *  sealed onto a compiled emitter for the artifact under test -- CPU-MLIR for
     *  nd4j-native, one of NVRTC/PTX/Triton for CUDA -- and that DSP recorded zero FALLBACK
     *  events for the run. Reaching {@code PlanPhase.REPLAYING} alone does not prove this: a
     *  slot-by-slot native run also reaches REPLAYING under {@code GraphExecutionMode.AUTO}
     *  and is trivially bit-exact (it is just running the native op), which would make the
     *  preceding bit-exact check a false pass for exactly the regression this suite exists to
     *  catch -- MOMENTS silently never running on the compiled lane at all. Must be called
     *  after {@link #beginDiagnostics()} armed diagnostics and at least one
     *  {@code sd.output(...)} call has executed. */
    private static void assertCompiledOnExpectedBackend(SameDiff sd, String label) {
        DspHandle handle = sd.dsp();
        assertTrue(handle.isCompiled(), label + ": plan was never compiled -- DSP silently fell "
                + "back to native/slot-by-slot execution, which would make the preceding "
                + "bit-exact check a false pass");
        boolean cuda = Nd4j.backends().isCudaAvailable();
        boolean vulkan = Nd4j.getBackend().getClass().getSimpleName().contains("Vulkan");
        String[] expectedTokens = cuda
                ? new String[]{"NVRTC", "PTX", "Triton"}
                : vulkan
                ? new String[]{"Vulkan"}
                : new String[]{"MLIR CPU JIT", "CPU-MLIR"};
        int segments = handle.numSegments();
        boolean foundExpected = false;
        StringBuilder backends = new StringBuilder();
        for (int i = 0; i < segments; i++) {
            assertFalse(handle.isSegmentCaptureFailed(i), label + ": segment " + i + " capture failed");
            String backend = handle.segmentCompiledBackend(i);
            backends.append(i == 0 ? "" : ",").append(backend);
            if (backend != null) {
                for (String token : expectedTokens) {
                    if (backend.contains(token)) {
                        foundExpected = true;
                        break;
                    }
                }
            }
        }
        assertTrue(foundExpected, label + ": no segment sealed on an expected compiled backend ("
                + String.join("/", expectedTokens) + "); segment backends were [" + backends + "]. "
                + "Reaching REPLAYING is not sufficient proof -- a slot-by-slot native run also "
                + "reaches REPLAYING under AUTO and would be trivially bit-exact.");
        String diagnosticJson = DspDiagnostics.getJsonReport();
        Matcher fallbackMatcher = FALLBACK_EVENT.matcher(diagnosticJson == null ? "" : diagnosticJson);
        int fallbackCount = 0;
        while (fallbackMatcher.find()) {
            fallbackCount++;
        }
        assertTrue(fallbackCount == 0, label + ": expected zero DSP FALLBACK events but recorded "
                + fallbackCount + "; diagnostics: " + diagnosticJson);
    }
}
