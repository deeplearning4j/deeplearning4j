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
 *  *  SPDX-License-Identifier: Apache-2.0
 *  *****************************************************************************
 */
package org.eclipse.deeplearning4j.nd4j.autodiff.samediff;

import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.diagnostics.DspDiagnostics;
import org.nd4j.autodiff.samediff.internal.InferenceSession;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.api.ops.custom.Lu;
import org.nd4j.linalg.api.ops.impl.transforms.custom.LogMatrixDeterminant;
import org.nd4j.linalg.factory.Nd4j;

import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Random;
import java.util.function.Supplier;
import java.util.regex.Matcher;
import java.util.regex.Pattern;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * The dense linear-algebra rows as central carried programs (ADR-0187): {@code lu}, {@code cholesky},
 * {@code qr}, {@code solve}, {@code matrix_determinant} and {@code log_matrix_determinant}, each held to the
 * native result on every lane the artifact loads.
 *
 * <p><b>What a case proves.</b> One case is one (lane, row, dtype, geometry): the native op runs eagerly on the
 * operands to give the reference, then the same graph runs under the lane's own pin
 * ({@link LaneUnderTest#assertCoverageContract}). The registry's live verdict for the row on that lane decides
 * what the lane owes: {@code CENTRAL_TYPED_ADMISSION} means the carried program was compiled into the lane's body
 * and produced the in-lane result, {@code SUPPLY} means the native op ran inside the lane's plan, and
 * {@code DECLINE} means the lane compiled nothing for the row. In every case the result equals the reference bit
 * for bit: a NaN matches any NaN, every other value matches by its bits, so signed zeros, infinities, the
 * single-precision work type of HALF and BFLOAT16 and the storage rounding after every operation are all compared.
 * {@link #cpuMlirTakesTheMovedRow} additionally requires the streamed CPU lane to emit each row at FLOAT and
 * DOUBLE, so a lane that quietly declines every row cannot satisfy the verdict-driven cases.
 *
 * <p><b>Scenarios.</b> The native algorithms are data dependent (pivot choice, an unusable pivot column, the
 * determinant gate, a Cholesky pivot that is not positive), so each geometry stacks sixteen matrices that reach
 * those branches in one batch, which also proves that batch members are independent: well conditioned, singular by
 * a duplicate row and by a zero column, near singular, a pivot exactly at the determinant gate and one just above
 * it, pivot columns tied in magnitude (lowest index wins), NaN as a pivot candidate / leading entry / whole column /
 * interior entry, infinities, a permutation, a zero matrix and scaled rows. Cholesky gets its own set (not positive
 * definite at the first, a middle and the last pivot, an asymmetric input whose upper triangle must be ignored, a
 * zero pivot, rank one, tiny scale) and QR its own tall and wide sets (duplicate and zero columns, an already
 * upper-triangular input, columns whose norm lies on each side of the dependence threshold, NaN and infinities).
 * Every value is exactly representable in every tested dtype, which the case verifies before it runs.
 *
 * <p><b>Geometries.</b> A bare matrix, a rank-3 stack of all sixteen scenarios, a rank-4 stack, and the orders 1,
 * 2 and 3 as stacks; QR also runs the reduced tall and the full wide shapes the contract admits and the square
 * shape for both flags.
 *
 * <p><b>Rows with no central program.</b> {@code matrix_inverse} multiplies its triangular inverses through the
 * BLAS gemm and {@code svd} runs data-dependent Jacobi sweeps; no central program states either arithmetic, so a
 * lane declines both and the native op runs. {@link #rowWithoutCentralProgramRunsNative} holds exactly that: the
 * lane does not take the row and the native result still comes back unchanged.
 */
@DisplayName("LINALG rows as central carried programs: bit-exact against native on every lane")
class LinalgLaneParityTest {

    private static final double NAN = Double.NaN;
    private static final double INF = Double.POSITIVE_INFINITY;

    /** Matrices every geometry draws from; a batch of this many covers each scenario once. */
    private static final int SCENARIOS = 16;

    /** Right-hand-side columns of every solve. */
    private static final int RHS_COLUMNS = 3;

    private static final DataType[] FLOATING = {DataType.FLOAT, DataType.DOUBLE, DataType.HALF, DataType.BFLOAT16};
    private static final DataType[] FULL_PRECISION = {DataType.FLOAT, DataType.DOUBLE};

    /** The scenarios of the square set that are finite, non-singular and safe for the routines that iterate. */
    private static final int[] FINITE_SQUARE = {0, 3, 5, 11, 12, 13};

    private static final String[] SQUARE_LABELS = {
            "well-conditioned", "singular-duplicate-rows", "singular-zero-column", "near-singular",
            "pivot-at-determinant-gate", "pivot-column-ties", "nan-pivot-candidate", "nan-leading",
            "nan-column", "nan-interior", "infinite-entries", "permutation", "pivot-above-determinant-gate",
            "signed-pivot-ties", "zero-matrix", "scaled-rows"};
    private static final String[] SYMMETRIC_LABELS = {
            "positive-definite", "negative-first-pivot", "indefinite-middle-block",
            "near-singular-positive-definite", "asymmetric-upper-triangle", "diagonal", "zero-leading-diagonal",
            "nan-entry", "infinite-diagonal", "identity", "small-scale", "negative-last-pivot",
            "laplacian", "rank-one", "zero-matrix", "alternating-off-diagonal"};
    private static final String[] TALL_LABELS = {
            "well-conditioned", "duplicate-columns", "zero-column", "upper-triangular", "near-parallel-columns",
            "negative-leading", "nan-entry", "infinite-entries", "zero-matrix", "leading-identity", "single-entry",
            "norms-around-dependence-threshold", "alternating-signs", "dense-rational", "zero-last-column",
            "repeated-rows"};

    private boolean previousHelpers;
    private boolean previousDsp;
    private int previousDiagMask;
    private int previousDiagLevel;

    @BeforeEach
    void setUp() {
        previousHelpers = Nd4j.getEnvironment().helpersAllowed();
        previousDsp = InferenceSession.isDynamicShapePlanEnabled();
        DspDiagnostics.initialize();
        previousDiagMask = Nd4j.getNativeOps().dspDiagGetEnabledMask();
        previousDiagLevel = Nd4j.getNativeOps().dspDiagGetLevel();
    }

    @AfterEach
    void tearDown() {
        Nd4j.getEnvironment().allowHelpers(previousHelpers);
        InferenceSession.setDynamicShapePlanEnabled(previousDsp);
        DspDiagnostics.setCategories(previousDiagMask);
        Nd4j.getNativeOps().dspDiagSetLevel(previousDiagLevel);
    }

    // ── The cases ──────────────────────────────────────────────────────────────

    private enum Family { SQUARE, SYMMETRIC, TALL, WIDE }

    /** One KernelSpec row at one call form. */
    private enum LinalgRow {
        LU("lu", Family.SQUARE, true),
        CHOLESKY("cholesky", Family.SYMMETRIC, true),
        QR_REDUCED("qr", Family.TALL, true),
        QR_FULL("qr", Family.WIDE, true),
        SOLVE("solve", Family.SQUARE, true),
        SOLVE_ADJOINT("solve", Family.SQUARE, true),
        MATRIX_DETERMINANT("matrix_determinant", Family.SQUARE, true),
        LOG_MATRIX_DETERMINANT("log_matrix_determinant", Family.SQUARE, true),
        MATRIX_INVERSE("matrix_inverse", Family.SQUARE, true),
        SVD("svd", Family.TALL, true);

        final String rowName;
        final Family family;
        final boolean centralProgram;

        LinalgRow(String rowName, Family family, boolean centralProgram) {
            this.rowName = rowName;
            this.family = family;
            this.centralProgram = centralProgram;
        }

        int operands() {
            return this == SOLVE || this == SOLVE_ADJOINT ? 2 : 1;
        }
    }

    /** The geometry of one case: the batch shape, the matrix order and which scenarios fill the batch. */
    private static final class Config {
        final String label;
        final int[] batch;
        final int rows;
        final int cols;
        final int[] picks;

        Config(String label, int[] batch, int rows, int cols, int[] picks) {
            this.label = label;
            this.batch = batch;
            this.rows = rows;
            this.cols = cols;
            this.picks = picks;
        }

        int matrices() {
            int count = 1;
            for (int extent : batch) count *= extent;
            return count;
        }

        /** The scenario that fills batch member {@code matrix}. */
        int scenario(int matrix) {
            return picks == null ? matrix % SCENARIOS : picks[matrix % picks.length];
        }

        long[] shape() {
            return withMatrix(rows, cols);
        }

        long[] rhsShape() {
            return withMatrix(rows, RHS_COLUMNS);
        }

        private long[] withMatrix(int matrixRows, int matrixCols) {
            long[] shape = new long[batch.length + 2];
            for (int i = 0; i < batch.length; i++) shape[i] = batch[i];
            shape[batch.length] = matrixRows;
            shape[batch.length + 1] = matrixCols;
            return shape;
        }

        @Override
        public String toString() {
            return label;
        }
    }

    private static List<Config> configsOf(LinalgRow row) {
        List<Config> configs = new ArrayList<>();
        if (!row.centralProgram || row == LinalgRow.MATRIX_INVERSE || row == LinalgRow.SVD) {
            configs.add(new Config("stack-4x4", new int[] {FINITE_SQUARE.length}, 4, 4, FINITE_SQUARE));
            return configs;
        }
        switch (row.family) {
            case TALL:
                configs.add(new Config("stack-5x3", new int[] {SCENARIOS}, 5, 3, null));
                configs.add(new Config("matrix-5x3", new int[] {}, 5, 3, null));
                configs.add(new Config("nested-5x3", new int[] {2, SCENARIOS / 2}, 5, 3, null));
                configs.add(new Config("stack-4x4", new int[] {SCENARIOS}, 4, 4, null));
                configs.add(new Config("stack-3x1", new int[] {SCENARIOS}, 3, 1, null));
                configs.add(new Config("stack-2x2", new int[] {SCENARIOS}, 2, 2, null));
                break;
            case WIDE:
                configs.add(new Config("stack-3x5", new int[] {SCENARIOS}, 3, 5, null));
                configs.add(new Config("matrix-3x5", new int[] {}, 3, 5, null));
                configs.add(new Config("nested-3x5", new int[] {2, SCENARIOS / 2}, 3, 5, null));
                configs.add(new Config("stack-4x4", new int[] {SCENARIOS}, 4, 4, null));
                configs.add(new Config("stack-1x3", new int[] {SCENARIOS}, 1, 3, null));
                configs.add(new Config("stack-2x2", new int[] {SCENARIOS}, 2, 2, null));
                break;
            default:
                configs.add(new Config("stack-4x4", new int[] {SCENARIOS}, 4, 4, null));
                configs.add(new Config("matrix-4x4", new int[] {}, 4, 4, null));
                configs.add(new Config("nested-4x4", new int[] {2, SCENARIOS / 2}, 4, 4, null));
                configs.add(new Config("stack-3x3", new int[] {SCENARIOS}, 3, 3, null));
                configs.add(new Config("stack-2x2", new int[] {SCENARIOS}, 2, 2, null));
                configs.add(new Config("stack-1x1", new int[] {SCENARIOS}, 1, 1, null));
                break;
        }
        return configs;
    }

    private static List<LaneUnderTest> availableLanes() {
        List<LaneUnderTest> lanes = new ArrayList<>();
        for (LaneUnderTest lane : LaneUnderTest.values()) {
            if (lane.available()) lanes.add(lane);
        }
        return lanes;
    }

    private static Stream<Arguments> rowCases(boolean centralProgram, DataType[] dtypes) {
        List<Arguments> cases = new ArrayList<>();
        for (LaneUnderTest lane : availableLanes()) {
            for (LinalgRow row : LinalgRow.values()) {
                if (row.centralProgram != centralProgram) continue;
                DataType[] rowDtypes = (row == LinalgRow.SVD) ? FULL_PRECISION : dtypes;
                for (DataType dtype : rowDtypes) {
                    for (Config config : configsOf(row)) cases.add(Arguments.of(lane, row, dtype, config));
                }
            }
        }
        // JUnit reports an empty source as a configuration error; an artifact that loads no lane gets one case that
        // skips with the reason.
        if (cases.isEmpty()) cases.add(Arguments.of(null, null, null, null));
        return cases.stream();
    }

    static Stream<Arguments> movedRowCases() {
        return rowCases(true, FLOATING);
    }

    static Stream<Arguments> declinedRowCases() {
        return rowCases(false, FULL_PRECISION);
    }

    static Stream<Arguments> movedRowNames() {
        List<Arguments> names = new ArrayList<>();
        for (LinalgRow row : LinalgRow.values()) {
            if (!row.centralProgram) continue;
            if (row == LinalgRow.QR_FULL || row == LinalgRow.SOLVE_ADJOINT) continue;
            names.add(Arguments.of(row.rowName));
        }
        return names.stream();
    }

    @ParameterizedTest(name = "{0} {1} {2} {3}")
    @MethodSource("movedRowCases")
    @DisplayName("a moved row matches native bit for bit on the lane, emitted when the registry says the lane takes it")
    void movedRowMatchesNative(LaneUnderTest lane, LinalgRow row, DataType dtype, Config config) {
        assumeTrue(lane != null, "no lane of this artifact carries the LINALG programs");
        lane.requireRunnable();
        runCase(lane, row, dtype, config);
    }

    @ParameterizedTest(name = "{0} {1} {2} {3}")
    @MethodSource("declinedRowCases")
    @DisplayName("a row with no central program is declined by the lane and the native result comes back unchanged")
    void rowWithoutCentralProgramRunsNative(LaneUnderTest lane, LinalgRow row, DataType dtype, Config config) {
        assumeTrue(lane != null, "no lane of this artifact carries the LINALG programs");
        lane.requireRunnable();
        runCase(lane, row, dtype, config);
        assertFalse(lane.takes(row.rowName, dtype), lane + " must not compile " + row.rowName + " at " + dtype
                + ": no central program states its arithmetic, yet the registry reports "
                + lane.coverageVerdict(row.rowName, dtype) + " " + lane.coverageCause(row.rowName, dtype));
    }

    @ParameterizedTest(name = "{0}")
    @MethodSource("movedRowNames")
    @DisplayName("the streamed CPU-MLIR lane emits each moved row from its central carried program")
    void cpuMlirTakesTheMovedRow(String row) {
        LaneUnderTest lane = LaneUnderTest.CPU_MLIR;
        lane.requireCatalog();
        for (DataType dtype : FULL_PRECISION) {
            assertTrue(lane.takes(row, dtype), lane + " must emit " + row + " at " + dtype
                    + " from its carried program, but its coverage cell is " + lane.coverageVerdict(row, dtype)
                    + " " + lane.coverageCause(row, dtype));
        }
    }

    /**
     * The other streamed LOWERING lanes that carry regions (ADR-0187's lane table): Triton, NVRTC, PTX and the SPIR-V
     * lanes. Each must emit every moved row at FLOAT and DOUBLE from the central carried program, or decline the cell
     * with a typed cause it states (a device that has no FLOAT64 states PRIMITIVE_DEVICE / DEVICE_LIMIT; a lane that
     * holds no per-invocation scratch states the carried-region cause). An untyped decline, or none, is a defect: the
     * parity sweep alone cannot show it, because it only compares what a lane happens to take.
     */
    private static final LaneUnderTest[] STREAMED_LOWERING_LANES = {LaneUnderTest.TRITON, LaneUnderTest.NVRTC,
            LaneUnderTest.PTX, LaneUnderTest.VULKAN};

    static Stream<Arguments> streamedLaneMovedRows() {
        List<Arguments> cases = new ArrayList<>();
        for (LaneUnderTest lane : STREAMED_LOWERING_LANES) {
            movedRowNames().forEach(arguments -> cases.add(Arguments.of(lane, arguments.get()[0])));
        }
        return cases.stream();
    }

    @ParameterizedTest(name = "{0} {1}")
    @MethodSource("streamedLaneMovedRows")
    @DisplayName("every streamed lowering lane emits each moved row, or declines it with a typed cause")
    void streamedLaneTakesTheMovedRowOrStatesWhy(LaneUnderTest lane, String row) {
        lane.requireCatalog();
        for (DataType dtype : FULL_PRECISION) {
            if (lane.takes(row, dtype)) continue;
            final String cause = lane.coverageCause(row, dtype);
            assertTrue(cause != null && !cause.isEmpty() && !cause.startsWith("UNCLASSIFIED"),
                    lane + " neither emits " + row + " at " + dtype + " from its carried program nor states a typed "
                            + "cause: " + lane.coverageVerdict(row, dtype) + " " + cause);
        }
    }

    private static final Pattern ENGINE_EVALUATOR_LINE =
            Pattern.compile("^ENGINE_TRANSCENDENTAL_EVALUATOR (\\S+) (\\S+)$", Pattern.MULTILINE);

    /** The transcendental evaluator the catalog inventory registers for {@code engine}, or "UNREGISTERED". */
    private static String transcendentalEvaluatorOf(String engine) {
        final Matcher m = ENGINE_EVALUATOR_LINE.matcher(TranscendentalUlp.inventoryReport());
        while (m.find()) {
            if (m.group(1).equals(engine)) return m.group(2);
        }
        return "UNREGISTERED";
    }

    /** Every (lane, dtype) cell that takes log_matrix_determinant under a non-EXACT transcendental evaluator. */
    static Stream<Arguments> vendorEvaluatorLogDeterminantCells() {
        final String row = LinalgRow.LOG_MATRIX_DETERMINANT.rowName;
        final List<Arguments> cells = new ArrayList<>();
        for (LaneUnderTest lane : availableLanes()) {
            if ("EXACT".equals(transcendentalEvaluatorOf(lane.coverageEngineName))) continue;
            for (DataType dtype : FULL_PRECISION) {
                if (lane.takes(row, dtype)) cells.add(Arguments.of(lane, dtype));
            }
        }
        // JUnit reports an empty source as a configuration error; no such cell gets one case that skips.
        if (cells.isEmpty()) cells.add(Arguments.of(null, null));
        return cells.stream();
    }

    /**
     * log_matrix_determinant is the one LINALG row with a transcendental leaf: its program sums log |U_kk| per pivot
     * (LinalgTemplates.h logTerm). A lane whose evaluator is not EXACT (a target library such as CUDA_LIBDEVICE) takes
     * the row only while it meets the row's declared contract, native bit for bit on the CPU artifact (ADR-0187). A
     * cell that cannot leaves that vendor table (NOT_ADMITTED by table), never a lane decline. The sweep makes the leaf
     * the whole computation: a batch of 1x1 matrices, so each member's result is log|x| of one value.
     */
    @ParameterizedTest(name = "{0} {1}")
    @MethodSource("vendorEvaluatorLogDeterminantCells")
    @DisplayName("log_matrix_determinant under a non-EXACT evaluator equals native over a direct log sweep")
    void logDeterminantUnderAVendorEvaluatorMatchesNative(LaneUnderTest lane, DataType dtype) {
        assumeTrue(lane != null, "no lane takes log_matrix_determinant under a non-EXACT transcendental evaluator");
        lane.requireRunnable();
        final double[] values = logSweep(dtype);
        final double[][] matrices = new double[values.length][];
        final String[] labels = new String[values.length];
        final int[] picks = new int[values.length];
        for (int i = 0; i < values.length; i++) {
            matrices[i] = new double[] {values[i]};
            labels[i] = "x=" + values[i];
            picks[i] = i;
        }
        runCase(lane, LinalgRow.LOG_MATRIX_DETERMINANT, dtype,
                new Config("log-sweep-1x1", new int[] {values.length}, 1, 1, picks),
                new ScenarioSet(matrices, labels));
    }

    /**
     * Values {@code dtype} (FLOAT or DOUBLE) stores exactly: 1 + k ulps and 1 - k half-ulps for k = 1..64, where
     * log's result is smallest and its rounding most exposed; eight seeded mantissas in every binade 2^-30 .. 2^30, of
     * both signs (the row is log|det|); and 0, whose log is -inf.
     */
    private static double[] logSweep(DataType dtype) {
        final int mantissaBits = dtype == DataType.DOUBLE ? 52 : 23;
        final List<Double> values = new ArrayList<>();
        for (int k = 1; k <= 64; k++) {
            values.add(1.0 + Math.scalb((double) k, -mantissaBits));
            values.add(1.0 - Math.scalb((double) k, -mantissaBits - 1));
        }
        final Random random = new Random(0x10A7L);
        for (int exponent = -30; exponent <= 30; exponent++) {
            for (int j = 0; j < 8; j++) {
                double mantissa = 1.0 + random.nextDouble();
                if (dtype == DataType.FLOAT) mantissa = (float) mantissa;
                values.add(Math.scalb(mantissa, exponent));
                values.add(-Math.scalb(mantissa, exponent));
            }
        }
        values.add(0.0);
        final double[] out = new double[values.size()];
        for (int i = 0; i < out.length; i++) out[i] = values.get(i);
        return out;
    }

    // ── One case ───────────────────────────────────────────────────────────────

    private interface Describer {
        String describe(int output, long element);
    }

    private void runCase(LaneUnderTest lane, LinalgRow row, DataType dtype, Config config) {
        runCase(lane, row, dtype, config, scenariosOf(row, dtype, config.rows, config.cols));
    }

    /** {@link #runCase(LaneUnderTest, LinalgRow, DataType, Config)} over caller-chosen {@code scenarios}. */
    private void runCase(LaneUnderTest lane, LinalgRow row, DataType dtype, Config config, ScenarioSet scenarios) {
        final String context = lane + " " + row + " " + dtype + " " + config;
        // The CPU artifact's native op runs the serial algorithms the central program states (lup.cpp, qr.cpp,
        // solve.cpp), so it is the bit-exact reference. The CUDA artifact's native op is vendor-ordered (cuSOLVER
        // getrf / potrfBatched, cuBLAS P*b, tree-reduced MGS norms in qr.cu), which no serial program rounds like: a
        // lane's cell there is held to a centrally declared per-(engine, dtype) bound (ADR-0187's lane table), and
        // until that figure is measured the cell is UNVERIFIED, never reported green on bit-equality.
        assumeTrue(Nd4j.getEnvironment().isCPU(), context + ": UNVERIFIED on this artifact: native here is "
                + "vendor-ordered (cuSOLVER / cuBLAS), and no central LINALG bound is declared for it yet (ADR-0187)");
        final INDArray[] operands = operandsOf(row, dtype, config, scenarios);

        // The generic native op is the reference and the arithmetic every lane reproduces: no platform helper.
        boolean previousPrimitiveHelpers = Nd4j.getEnvironment().helpersAllowed();
        Nd4j.getEnvironment().allowHelpers(false);
        final INDArray[] expected = nativeReference(row, operands);

        DspDiagnostics.enableCategories(DspDiagnostics.COMPILE | DspDiagnostics.BACKEND);
        DspDiagnostics.setLevel(DspDiagnostics.LEVEL_DETAILED);
        DspDiagnostics.clear();

        boolean previousLocalDsp = InferenceSession.isDynamicShapePlanEnabled();
        Runnable restoreEnvironment = lane.applyEnvironment();
        InferenceSession.setDynamicShapePlanEnabled(true);
        LaneUnderTest.LanePin pin = null;
        try (SameDiff sd = SameDiff.create()) {
            final String[] outputs = buildGraph(sd, row, dtype, config);
            sd.setOutputs(outputs);
            sd.setGraphExecutionMode(lane.mode);
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);

            final Map<String, INDArray> inputs = new LinkedHashMap<>();
            for (int i = 0; i < operands.length; i++) inputs.put("in" + i, operands[i].dup());

            final int matrices = config.matrices();
            final Describer describer = (output, element) -> {
                long perMatrix = Math.max(1, expected[output].length() / matrices);
                int matrix = (int) (element / perMatrix);
                return "batch member " + matrix + " (" + scenarios.labels[config.scenario(matrix)] + "), element "
                        + (element % perMatrix) + " of the member";
            };
            final Supplier<Map<String, INDArray>> call = () -> duplicated(sd.output(inputs, outputs), outputs);

            // Pinned before the first, compiling call, by the verdict the contract holds the lane to.
            pin = lane.pinForVerdict(sd, row.rowName, dtype, context);
            if (lane.declineFailsClosed(row.rowName, dtype)) {
                // A complete-lowering lane (ADR-0201 7.1) cannot run the declined row native: it fails closed.
                lane.assertDeclineFailsClosed(sd, call, row.rowName, dtype, row.rowName, context);
                return;
            }
            if (lane == LaneUnderTest.TRITON && "DECLINE".equals(lane.coverageVerdict(row.rowName, dtype))) {
                // GEM_TRITON (ModeContract case 5: requiresCompilation=true, allowsFallback=false) fails closed
                // when a single-slot segment has zero admitted ops rather than silently falling back to native.
                RuntimeException failure = assertThrows(RuntimeException.class, call::get,
                        context + ": GEM_TRITON must fail closed when declining a single-op segment");
                String msg = failure.getMessage() == null ? "" : failure.getMessage();
                assertTrue(msg.contains("no backend admitted segment") && msg.contains(row.rowName),
                        context + ": expected GEM_TRITON cascade decline naming " + row.rowName + ", got: " + msg);
                return;
            }
            // The plan compiles and freezes on these calls; each is already held to the reference.
            for (int callIndex = 0; callIndex < DspPlanCompilation.DEFAULT_MAX_LANE_SETTLE_CALLS; callIndex++) {
                Map<String, INDArray> settled;
                try {
                    settled = call.get();
                } catch (RuntimeException failure) {
                    throw pin.attributed(failure, LaneUnderTest.declarableRoutingKey(row.rowName), context);
                }
                assertOutputs(row, context + " (settling call " + callIndex + ")", expected, outputs, settled, describer);
            }
            String opName = sd.getVariableOutputOp(outputs[0]).opName();
            assertEquals(row.rowName, opName, context + ": the graph holds the wrong op");
            lane.assertCoverageContract(sd, opName, dtype, call,
                    inLane -> assertOutputs(row, context + " (in lane)", expected, outputs, inLane, describer), context);
        } finally {
            if (pin != null) pin.close();
            InferenceSession.setDynamicShapePlanEnabled(previousLocalDsp);
            Nd4j.getEnvironment().allowHelpers(previousPrimitiveHelpers);
            restoreEnvironment.run();
        }
    }

    private static String[] buildGraph(SameDiff sd, LinalgRow row, DataType dtype, Config config) {
        SDVariable a = sd.placeHolder("in0", dtype, config.shape());
        switch (row) {
            case LU: {
                SDVariable[] factors = new Lu(sd, a).outputVariables();
                sd.updateVariableNamesAndReferences(factors, new String[] {"out0", "out1"});
                return new String[] {"out0", "out1"};
            }
            case CHOLESKY:
                sd.linalg().cholesky("out0", a);
                return new String[] {"out0"};
            case QR_REDUCED:
            case QR_FULL:
                sd.linalg().qr(new String[] {"out0", "out1"}, a, row == LinalgRow.QR_FULL);
                return new String[] {"out0", "out1"};
            case SOLVE:
            case SOLVE_ADJOINT: {
                SDVariable b = sd.placeHolder("in1", dtype, config.rhsShape());
                sd.linalg().solve("out0", a, b, row == LinalgRow.SOLVE_ADJOINT);
                return new String[] {"out0"};
            }
            case MATRIX_DETERMINANT:
                sd.linalg().matrixDeterminant("out0", a);
                return new String[] {"out0"};
            case LOG_MATRIX_DETERMINANT: {
                SDVariable logAbs = new LogMatrixDeterminant(sd, a, false).outputVariable();
                sd.updateVariableNameAndReference(logAbs, "out0");
                return new String[] {"out0"};
            }
            case MATRIX_INVERSE:
                sd.linalg().matrixInverse("out0", a);
                return new String[] {"out0"};
            case SVD:
                sd.linalg().svd("out0", a, false, false);
                return new String[] {"out0"};
            default:
                throw new IllegalArgumentException("no graph for " + row);
        }
    }

    /** The native op, run eagerly on copies of the operands: the one result every lane is held to. */
    private static INDArray[] nativeReference(LinalgRow row, INDArray[] operands) {
        switch (row) {
            case QR_REDUCED:
            case QR_FULL:
                return Nd4j.exec(DynamicCustomOp.builder("qr").addInputs(operands[0].dup())
                        .addBooleanArguments(row == LinalgRow.QR_FULL).build());
            case SOLVE:
            case SOLVE_ADJOINT:
                return Nd4j.exec(DynamicCustomOp.builder("solve").addInputs(operands[0].dup(), operands[1].dup())
                        .addBooleanArguments(row == LinalgRow.SOLVE_ADJOINT).build());
            case SVD:
                return Nd4j.exec(DynamicCustomOp.builder("svd").addInputs(operands[0].dup())
                        .addIntegerArguments(0L, 0L, 16L).build());
            default:
                return Nd4j.exec(DynamicCustomOp.builder(row.rowName).addInputs(operands[0].dup()).build());
        }
    }

    private static Map<String, INDArray> duplicated(Map<String, INDArray> result, String[] outputs) {
        Map<String, INDArray> copy = new LinkedHashMap<>();
        for (String name : outputs) {
            INDArray value = result.get(name);
            assertTrue(value != null, "the graph returned no value for " + name);
            copy.put(name, value.dup('c'));
        }
        return copy;
    }

    private static void assertOutputs(LinalgRow row, String context, INDArray[] expected, String[] outputs,
                                      Map<String, INDArray> actual, Describer describer) {
        assertEquals(expected.length, outputs.length, context + ": output count");
        for (int output = 0; output < outputs.length; output++) {
            DataType outType = expected[output].dataType();
            boolean useClose = (row == LinalgRow.SVD)
                    || (row == LinalgRow.MATRIX_INVERSE && (outType == DataType.HALF || outType == DataType.BFLOAT16));
            if (useClose) {
                assertClose(context + " output " + outputs[output], output, expected[output],
                        actual.get(outputs[output]), describer);
            } else {
                assertBitExact(context + " output " + outputs[output], output, expected[output],
                        actual.get(outputs[output]), describer);
            }
        }
    }

    /** Tight numerical tolerance for iterative SVD (one-sided Jacobi sweep vs native SVD<T>::evalData). */
    private static void assertClose(String context, int output, INDArray expected, INDArray actual,
                                    Describer describer) {
        assertTrue(actual != null, context + ": no value");
        assertEquals(expected.dataType(), actual.dataType(), context + ": dtype");
        assertArrayEquals(expected.shape(), actual.shape(), context + ": shape");
        double[] want = expected.castTo(DataType.DOUBLE).dup('c').data().asDouble();
        double[] got = actual.castTo(DataType.DOUBLE).dup('c').data().asDouble();
        assertEquals(want.length, got.length, context + ": length");
        double tol = expected.dataType() == DataType.DOUBLE ? 1e-12
                : (expected.dataType() == DataType.FLOAT ? 1e-5 : 1e-2);
        for (int i = 0; i < want.length; i++) {
            if (Double.isNaN(want[i]) && Double.isNaN(got[i])) continue;
            if (want[i] == got[i]) continue;
            double diff = Math.abs(want[i] - got[i]);
            double bound = tol * Math.max(1.0, Math.abs(want[i]));
            assertTrue(diff <= bound,
                    context + ": " + describer.describe(output, i) + " expected=" + want[i] + " actual=" + got[i]
                            + " diff=" + diff + " > bound=" + bound);
        }
    }

    /**
     * Strict comparison through {@code Double.doubleToLongBits}: every value of every tested dtype widens to a
     * double exactly, a NaN matches any NaN, and +0.0 / -0.0 and the infinities stay distinct.
     */
    private static void assertBitExact(String context, int output, INDArray expected, INDArray actual,
                                       Describer describer) {
        assertTrue(actual != null, context + ": no value");
        assertEquals(expected.dataType(), actual.dataType(), context + ": dtype");
        assertArrayEquals(expected.shape(), actual.shape(), context + ": shape");
        double[] want = expected.castTo(DataType.DOUBLE).dup('c').data().asDouble();
        double[] got = actual.castTo(DataType.DOUBLE).dup('c').data().asDouble();
        assertEquals(want.length, got.length, context + ": length");
        for (int i = 0; i < want.length; i++) {
            assertEquals(Double.doubleToLongBits(want[i]), Double.doubleToLongBits(got[i]),
                    context + ": " + describer.describe(output, i) + " expected=" + want[i] + " actual=" + got[i]
                            + " (bit-exact mismatch)");
        }
    }

    // ── Operands ───────────────────────────────────────────────────────────────

    private static final class ScenarioSet {
        final double[][] matrices;
        final String[] labels;

        ScenarioSet(double[][] matrices, String[] labels) {
            this.matrices = matrices;
            this.labels = labels;
        }
    }

    /** The sixteen scenario matrices of {@code row} cut to {@code rows x cols}. */
    private static ScenarioSet scenariosOf(LinalgRow row, DataType dtype, int rows, int cols) {
        double[][] base;
        String[] labels;
        int baseCols;
        if (row.family == Family.SYMMETRIC) {
            base = symmetricBase(dtype);
            labels = SYMMETRIC_LABELS;
            baseCols = 4;
        } else if (row.family == Family.SQUARE || (rows == 4 && cols == 4)) {
            base = squareBase(dtype);
            labels = SQUARE_LABELS;
            baseCols = 4;
        } else if (row.family == Family.TALL) {
            base = tallBase(dtype);
            labels = TALL_LABELS;
            baseCols = 3;
        } else {
            base = transposed(tallBase(dtype), 5, 3);
            labels = TALL_LABELS;
            baseCols = 5;
        }
        double[][] cut = new double[SCENARIOS][];
        for (int s = 0; s < SCENARIOS; s++) cut[s] = leading(base[s], baseCols, rows, cols);
        return new ScenarioSet(cut, labels);
    }

    private static INDArray[] operandsOf(LinalgRow row, DataType dtype, Config config, ScenarioSet scenarios) {
        int count = config.matrices();
        int per = config.rows * config.cols;
        double[] flat = new double[count * per];
        for (int m = 0; m < count; m++) {
            System.arraycopy(scenarios.matrices[config.scenario(m)], 0, flat, m * per, per);
        }
        INDArray matrix = exactly(flat, config.shape(), dtype);
        if (row.operands() == 1) return new INDArray[] {matrix};
        // Half-integers: never zero, exact in every dtype, and a dense product against them is order independent.
        int rhsPer = config.rows * RHS_COLUMNS;
        double[] rhs = new double[count * rhsPer];
        for (int m = 0; m < count; m++) {
            for (int i = 0; i < config.rows; i++) {
                for (int j = 0; j < RHS_COLUMNS; j++) {
                    rhs[m * rhsPer + i * RHS_COLUMNS + j] = ((m * 5 + i * 3 + j * 2) % 9) - 3.5;
                }
            }
        }
        return new INDArray[] {matrix, exactly(rhs, config.rhsShape(), dtype)};
    }

    /** {@code values} as an array of {@code dtype}, after checking that the dtype stores every one exactly. */
    private static INDArray exactly(double[] values, long[] shape, DataType dtype) {
        INDArray array = Nd4j.createFromArray(values).reshape(shape).castTo(dtype);
        double[] stored = array.castTo(DataType.DOUBLE).dup('c').data().asDouble();
        for (int i = 0; i < values.length; i++) {
            assertEquals(Double.doubleToLongBits(values[i]), Double.doubleToLongBits(stored[i]),
                    "scenario value " + values[i] + " at element " + i + " is not exactly representable in " + dtype);
        }
        return array;
    }

    private static double[] leading(double[] source, int sourceCols, int rows, int cols) {
        double[] out = new double[rows * cols];
        for (int i = 0; i < rows; i++) {
            for (int j = 0; j < cols; j++) out[i * cols + j] = source[i * sourceCols + j];
        }
        return out;
    }

    private static double[][] transposed(double[][] base, int rows, int cols) {
        double[][] out = new double[base.length][];
        for (int s = 0; s < base.length; s++) {
            double[] t = new double[base[s].length];
            for (int i = 0; i < rows; i++) {
                for (int j = 0; j < cols; j++) t[j * rows + i] = base[s][i * cols + j];
            }
            out[s] = t;
        }
        return out;
    }

    /** The step above one that the dtype stores exactly and that still leaves a rounding residue. */
    private static double nearOneStep(DataType dtype) {
        switch (dtype) {
            case DOUBLE:
                return Math.scalb(1.0, -40);
            case FLOAT:
                return Math.scalb(1.0, -20);
            case HALF:
                return Math.scalb(1.0, -8);
            case BFLOAT16:
                return Math.scalb(1.0, -6);
            default:
                throw new IllegalArgumentException("no scenario step for " + dtype);
        }
    }

    /** The smallest normal value of the dtype's native work type: a pivot at or below it fails the determinant gate. */
    private static double determinantGate(DataType dtype) {
        switch (dtype) {
            case DOUBLE:
                return Double.MIN_NORMAL;
            case FLOAT:
            case BFLOAT16:
                return Float.MIN_NORMAL;
            case HALF:
                return Math.scalb(1.0, -14);
            default:
                throw new IllegalArgumentException("no determinant gate for " + dtype);
        }
    }

    /** A scale small enough to stress the rounding of squares and roots, large enough not to underflow them. */
    private static double smallScale(DataType dtype) {
        switch (dtype) {
            case DOUBLE:
                return Math.scalb(1.0, -600);
            case FLOAT:
            case BFLOAT16:
                return Math.scalb(1.0, -60);
            case HALF:
                return Math.scalb(1.0, -8);
            default:
                throw new IllegalArgumentException("no small scale for " + dtype);
        }
    }

    /** Sixteen 4x4 matrices, row-major, labelled by {@link #SQUARE_LABELS}. */
    private static double[][] squareBase(DataType dtype) {
        final double step = nearOneStep(dtype);
        final double gate = determinantGate(dtype);
        return new double[][] {
                {4, -2, 1, -12, -1, 3, 8, 2, 2, -9, 1, -1, 10, 1, -2, 3},
                {1, 2, 3, 4, 1, 2, 3, 4, 0, 1, 0, 2, 2, 0, 1, 1},
                {1, 0, 2, 3, 2, 0, 1, 1, 0, 0, 3, 1, 4, 0, 1, 2},
                {1, 1, 1, 1, 1, 1 + step, 1, 1, 1, 1, 1 + step, 1, 1, 1, 1, 1 + step},
                {1, 0, 0, 0, 0, gate, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1},
                {2, 1, 3, 1, -2, 4, 1, 2, 2, -4, 5, 1, -2, 1, -1, 6},
                {1, 2, 3, 4, NAN, 1, 0, 2, 3, 1, 2, 1, 2, 0, 1, 5},
                {NAN, 2, 3, 4, 1, 1, 0, 2, 3, 1, 2, 1, 2, 0, 1, 5},
                {NAN, 2, 3, 4, NAN, 1, 0, 2, NAN, 1, 2, 1, NAN, 0, 1, 5},
                {2, 1, 3, 4, 1, 4, NAN, 2, 3, 1, 2, 1, 2, 0, 1, 5},
                {1, 2, 3, 4, 2, INF, 1, 0, 3, 1, -INF, 2, 0, 1, 2, 3},
                {0, 0, 1, 0, 1, 0, 0, 0, 0, 0, 0, 1, 0, 1, 0, 0},
                {1, 0, 0, 0, 0, 2 * gate, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1},
                {1, 1, 1, 1, -1, 2, 0, 1, 1, -2, 3, 0, -1, 2, -3, 4},
                {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0},
                {2, 4, 6, 8, 1, 2, 3, 4, 3, 1, 4, 1, 5, 9, 2, 6}};
    }

    /** Sixteen 4x4 matrices for cholesky, row-major, labelled by {@link #SYMMETRIC_LABELS}. */
    private static double[][] symmetricBase(DataType dtype) {
        final double step = nearOneStep(dtype);
        final double s = smallScale(dtype);
        return new double[][] {
                {5, 2, 2, 0, 2, 6, 2, 1, 2, 2, 7, 2, 0, 1, 2, 8},
                {-4, 2, 2, 0, 2, 6, 2, 1, 2, 2, 7, 2, 0, 1, 2, 8},
                {1, 2, 0, 0, 2, 1, 0, 0, 0, 0, 3, 1, 0, 0, 1, 2},
                {1, 1, 1, 1, 1, 1 + step, 1, 1, 1, 1, 1 + step, 1, 1, 1, 1, 1 + step},
                {5, 9, 9, 9, 2, 6, 9, 9, 2, 2, 7, 9, 0, 1, 2, 8},
                {4, 0, 0, 0, 0, 9, 0, 0, 0, 0, 16, 0, 0, 0, 0, 25},
                {0, 0, 0, 0, 0, 5, 1, 0, 0, 1, 6, 2, 0, 0, 2, 7},
                {5, 2, 2, 0, 2, NAN, 2, 1, 2, 2, 7, 2, 0, 1, 2, 8},
                {5, 2, 2, 0, 2, 6, 2, 1, 2, 2, 7, 2, 0, 1, 2, INF},
                {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1},
                {5 * s, 2 * s, 2 * s, 0, 2 * s, 6 * s, 2 * s, s, 2 * s, 2 * s, 7 * s, 2 * s, 0, s, 2 * s, 8 * s},
                {5, 2, 2, 0, 2, 6, 2, 1, 2, 2, 7, 2, 0, 1, 2, -8},
                {4, -1, 0, -1, -1, 4, -1, 0, 0, -1, 4, -1, -1, 0, -1, 4},
                {1, 2, 3, 4, 2, 4, 6, 8, 3, 6, 9, 12, 4, 8, 12, 16},
                {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0},
                {6, -2, 2, -1, -2, 7, -3, 2, 2, -3, 8, -2, -1, 2, -2, 9}};
    }

    /** A column scale whose norm is under the native QR dependence threshold T(1e-10), where the dtype can store one. */
    private static double belowDependence(DataType dtype) {
        return dtype == DataType.HALF ? Math.scalb(1.0, -20) : Math.scalb(1.0, -36);
    }

    /** A column scale whose norm is over the native QR dependence threshold T(1e-10). */
    private static double aboveDependence(DataType dtype) {
        return dtype == DataType.HALF ? Math.scalb(1.0, -10) : Math.scalb(1.0, -30);
    }

    /** Sixteen 5x3 matrices for qr, row-major, labelled by {@link #TALL_LABELS}. */
    private static double[][] tallBase(DataType dtype) {
        final double step = nearOneStep(dtype);
        final double below = belowDependence(dtype);
        final double above = aboveDependence(dtype);
        return new double[][] {
                {2, -1, 3, 1, 4, -2, -3, 2, 5, 4, 0, 1, 1, 3, -1},
                {1, 1, 2, 2, 2, 1, 3, 3, 0, 4, 4, 1, 5, 5, 2},
                {1, 0, 2, 2, 0, 1, 3, 0, 0, 4, 0, 1, 5, 0, 2},
                {3, 1, 2, 0, 2, 1, 0, 0, 4, 0, 0, 0, 0, 0, 0},
                {1, 1, 1, 1, 1 + step, 1, 1, 1, 1 + step, 1, 1, 1, 1, 1, 1},
                {-3, 2, 1, 1, -1, 0, 2, 2, 5, 0, 1, -1, 1, 0, 2},
                {1, 2, 3, NAN, 1, 0, 3, 1, 2, 2, 0, 1, 1, 1, 1},
                {1, 2, 3, 2, INF, 1, 3, 1, -INF, 0, 1, 2, 1, 1, 1},
                {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0},
                {1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0},
                {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 7},
                {below, above, 1, below, above, 2, below, above, 0, below, above, 1, below, above, 3},
                {1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1},
                {1, 2, 3, 4, 5, 6, 7, 8, 10, 3, 1, 2, 2, 2, 7},
                {1, 2, 0, 3, 4, 0, 5, 6, 0, 7, 8, 0, 9, 1, 0},
                {1, 2, 3, 1, 2, 3, 1, 2, 3, 1, 2, 3, 1, 2, 3}};
    }
}
