/*
 * Copyright (c) Eclipse Deeplearning4j
 * SPDX-License-Identifier: Apache-2.0
 */
package org.eclipse.deeplearning4j.nd4j.autodiff.samediff;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.regex.Matcher;
import java.util.regex.Pattern;
import java.util.stream.Stream;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.execution.BackendPlanManager;
import org.nd4j.autodiff.samediff.execution.DspHandle;
import org.nd4j.autodiff.samediff.internal.InferenceSession;
import org.nd4j.common.tests.tags.TagNames;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.contract.KernelSpecContract;
import org.nd4j.linalg.api.ops.impl.indexaccum.FirstIndex;
import org.nd4j.linalg.api.ops.impl.indexaccum.LastIndex;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.indexing.conditions.Condition;
import org.nd4j.linalg.indexing.conditions.Conditions;
import org.nd4j.nativeblas.NativeOps;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * FirstIndex / LastIndex expression-contract regression (ADR-0141 central
 * KernelSpec authority). Pins the native indexreduce match contract --
 * position of the first / last element matching the bound condition, -1 when
 * nothing matches (empty slice included), first-extreme ties lowest and
 * last-extreme ties highest -- across every dtype the central row declares
 * (F32 F16 BF16 F64 I32 I64 I8 I16 U8 U16 U32 U64, KernelSpecOpTable's
 * matchIndexRows: KDT_FLOAT_TYPES | KDT_INTEGER_TYPES), AND the real compiled
 * origin: the cpu_mlir lowering lane must answer these two rows
 * CENTRAL_TYPED_ADMISSION for all 12 declared dtypes and actually generate
 * them in a compiled DSP segment (existing LaneUnderTest.CPU_MLIR harness,
 * never a plain-native execution as compiled proof).
 *
 * Baseline (catalog-report.txt lines 16338-16499, BEFORE the shared
 * copySubtreeInto zero-arity-leaf hunk): all 24 cpu_mlir cells DECLINE with
 * cause TEMPLATE:REDUCE:MIN / TEMPLATE:REDUCE:MAX and reason
 * "cpu_mlir admission of indexreduce/FirstIndex|LastIndex failed: kernelspec:
 * ExprOp without an arity". The throw site is ReduceContract.cpp's
 * copySubtreeInto default arm: matchPositionProgram's map
 * (select(cond &lt; 0.5, c(sentinel), REDUCE_POSITION)) contains the arity-0
 * ExprOp::REDUCE_POSITION leaf, admitPasses builds every pass's step through
 * passGraphsPerSlotOf -&gt; reduceStepOf -&gt; copySubtreeInto, and that
 * arity-driven rebuild only handled arity 1/2/3 -- so the throw fired before
 * any lane table was consulted, for EVERY lane that walks the row (cpu_mlir,
 * mlx, openvino, triton; onednn_graph SUPPLies natively and never reaches
 * admission). exprOpArity(REDUCE_POSITION) itself is correct (0, KernelExpr.cpp);
 * the defect was the consumer's missing zero-arity leaf arm -- the same gap
 * composeExprGraph (KernelExprMath.cpp) had already closed for its own
 * rebuild. The first two tests below pin the native contract and pass both
 * before and after the hunk; the last two are the strict post-hunk regression
 * gate and FAIL without the hunk (they encode the fixed behavior by name,
 * never an admission bypass).
 */
@Tag(TagNames.FULL_CI)
@Tag("dsp")
public class IndexReduceExpressionContractRegressionTest {

    /** The 12 dtype tokens the central row declares, in report spelling. */
    private static final String[] COVERAGE_DTYPES = {"F32", "F16", "BF16", "F64", "I32", "I64",
            "I8", "I16", "U8", "U16", "U32", "U64"};
    private static final String FIRST_ROW = "indexreduce/FirstIndex";
    private static final String LAST_ROW = "indexreduce/LastIndex";
    private static final String CPU_MLIR_ENGINE = "cpu_mlir";
    private static final String CPU_MLIR_BACKEND = "MLIR CPU JIT";
    private static final String CPU_MLIR_SEGMENT_TAG = "MLIR";

    /** Every lane the map/finalize select's position-carrier sentinel actually compiles through
     *  (SruCentralContractParityTest's own proven lane set: the MLIR family's arith.select
     *  verification, Vulkan's SPIR-V select, and NVRTC/PTX's CUDA C ternary / selp text). */
    private static final LaneUnderTest[] POSITION_CARRIER_LANES = {
            LaneUnderTest.CPU_MLIR, LaneUnderTest.TRITON, LaneUnderTest.NVRTC,
            LaneUnderTest.PTX, LaneUnderTest.VULKAN
    };

    private static final Pattern COVERAGE_CELL =
            Pattern.compile("^COVERAGE (\\S+) (\\S+) (\\S+) (\\S+)", Pattern.MULTILINE);

    /** VALUES cast to dtype: small exactly-representable magnitudes for every storage width. */
    private static INDArray typed(long[] values, DataType dtype) {
        INDArray source = Nd4j.createFromArray(values);
        if (source.dataType() == dtype) {
            return source;
        }
        try (INDArray ignored = source) {
            return source.castTo(dtype);
        }
    }

    // exec(IndexAccumulation) returns the single INDArray result (OpExecutioner's
    // INDArray exec(IndexAccumulation)), never an INDArray[]: read the indices, then close the
    // result array this helper allocated.
    private static long[] firstIndexReference(INDArray input, Condition condition, long... dimensions) {
        try (INDArray result = Nd4j.getExecutioner().exec(new FirstIndex(input, condition, dimensions))) {
            return result.toLongVector();
        }
    }

    private static long[] lastIndexReference(INDArray input, Condition condition, long... dimensions) {
        try (INDArray result = Nd4j.getExecutioner().exec(new LastIndex(input, condition, dimensions))) {
            return result.toLongVector();
        }
    }

    private static boolean laneRegisteredIn(String report) {
        for (String line : report.split("\n")) {
            if (line.startsWith("COVERAGE_LANES ")) {
                return Arrays.asList(line.substring("COVERAGE_LANES ".length()).split(","))
                        .contains(CPU_MLIR_ENGINE);
            }
            if (line.startsWith("COVERAGE_TABLE_LANES ")) {
                return Arrays.asList(line.substring("COVERAGE_TABLE_LANES ".length()).split(","))
                        .contains(CPU_MLIR_ENGINE);
            }
        }
        return false;
    }

    /**
     * One SameDiff firstIndex/lastIndex reduction, evaluated and checked against
     * the explicit native-contract answer AND the direct executor result. The
     * SameDiff instance and this helper's own temporary arrays are closed here;
     * the dup handed to sd.var goes SameDiff-owned (SameDiff.close releases it,
     * never closed twice) and the feed array follows the harness's established
     * try-with-resources feed pattern.
     */
    private static void assertSameDiffMatchesNativeContract(INDArray input, Condition condition,
                                                            long[] expectedFirst, long[] expectedLast,
                                                            long[] reducedDimensions, String context) {
        assertSameDiffMatchesNativeContract(null, input, condition, expectedFirst, expectedLast,
                reducedDimensions, context);
    }

    /** Same contract as above, pinned to `lane` (null runs SameDiff's own default AUTO
     *  resolution, exactly like the no-lane overload). VULKAN is never set here: its
     *  {@link GraphExecutionMode} is process-wide, forced only by
     *  {@code -Dnd4j.dsp.graphExecutionMode=VULKAN} before the JVM starts
     *  ({@link LaneUnderTest#available()}), never per-SameDiff. */
    private static void assertSameDiffMatchesNativeContract(LaneUnderTest lane, INDArray input, Condition condition,
                                                            long[] expectedFirst, long[] expectedLast,
                                                            long[] reducedDimensions, String context) {
        DataType storage = input.dataType();
        long[] executorFirst = firstIndexReference(input, condition, reducedDimensions);
        long[] executorLast = lastIndexReference(input, condition, reducedDimensions);
        assertTrue(Arrays.equals(expectedFirst, executorFirst),
                context + ": native executor FirstIndex disagrees with the pinned contract: expected "
                        + Arrays.toString(expectedFirst) + " got " + Arrays.toString(executorFirst));
        assertTrue(Arrays.equals(expectedLast, executorLast),
                context + ": native executor LastIndex disagrees with the pinned contract: expected "
                        + Arrays.toString(expectedLast) + " got " + Arrays.toString(executorLast));
        try (SameDiff sd = SameDiff.create();
             INDArray feedArray = input.dup()) {
            SDVariable x = sd.var("in", input.dup());
            sd.math().firstIndex("first", x, condition, reducedDimensions);
            sd.math().lastIndex("last", x, condition, reducedDimensions);
            if (lane != null && lane != LaneUnderTest.VULKAN) {
                sd.setGraphExecutionMode(lane.mode);
            }
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);
            Map<String, INDArray> outputs = sd.output(Collections.singletonMap("in", feedArray),
                    "first", "last");
            long[] sameDiffFirst = outputs.get("first").toLongVector();
            long[] sameDiffLast = outputs.get("last").toLongVector();
            assertTrue(Arrays.equals(executorFirst, sameDiffFirst),
                    context + " (" + storage + "): SameDiff FirstIndex " + Arrays.toString(sameDiffFirst)
                            + " != native executor " + Arrays.toString(executorFirst));
            assertTrue(Arrays.equals(executorLast, sameDiffLast),
                    context + " (" + storage + "): SameDiff LastIndex " + Arrays.toString(sameDiffLast)
                            + " != native executor " + Arrays.toString(executorLast));
        }
    }

    /**
     * Native match contract, every declared dtype: ties keep the lowest position
     * for first / highest for last; no match is -1; a full-match slice spans
     * 0..count-1; a 2-D row reduction keeps C-order positions within the row.
     * The condition (greaterThan(0)) exercises the central
     * matchConditionWhenBound scalars (compare=0, mode=GREATER_THAN) the row
     * declares, exactly as the native MatchConditionBool mode table defines it.
     */
    @Test
    public void firstAndLastIndexNativeContractAcrossDtypesSlicesAndTies() {
        Condition greaterThanZero = Conditions.greaterThan(0);
        List<DataType> dtypes = Arrays.asList(DataType.FLOAT, DataType.HALF, DataType.BFLOAT16,
                DataType.DOUBLE, DataType.INT32, DataType.INT64, DataType.INT8, DataType.INT16,
                DataType.UINT8, DataType.UINT16, DataType.UINT32, DataType.UINT64);
        for (DataType dtype : dtypes) {
            String where = "indexreduce match contract";
            try (INDArray tiesBothSides = typed(new long[]{0, 3, 0, 3, 0}, dtype);
                 INDArray noMatch = typed(new long[]{0, 0, 0, 0, 0}, dtype);
                 INDArray allMatch = typed(new long[]{3, 3, 3}, dtype);
                 INDArray twoRows = Nd4j.createFromArray(new long[][]{{0, 3, 0}, {3, 0, 3}}).castTo(dtype)) {
                // Ties on BOTH sides of the single match at 1 and 3.
                assertSameDiffMatchesNativeContract(tiesBothSides, greaterThanZero,
                        new long[]{1}, new long[]{3}, new long[]{0}, where + " ties-both-sides");
                // No element matches: native stores startingIndexValue's -1.
                assertSameDiffMatchesNativeContract(noMatch, greaterThanZero,
                        new long[]{-1}, new long[]{-1}, new long[]{0}, where + " no-match");
                // Every element matches: the full position span.
                assertSameDiffMatchesNativeContract(allMatch, greaterThanZero,
                        new long[]{0}, new long[]{2}, new long[]{0}, where + " all-match");
                // Per-row positions in the reduced axes' own C order: row 0 [0,3,0] matches only
                // at position 1 (first == last == 1); row 1 [3,0,3] matches at 0 and 2.
                assertSameDiffMatchesNativeContract(twoRows, greaterThanZero,
                        new long[]{1, 0}, new long[]{1, 2}, new long[]{1}, where + " per-row C-order");
            }
        }
    }

    /**
     * The empty-slice arm of the same contract: a zero-length reduced axis folds
     * nothing, so the answer is startingIndexValue's -1 for BOTH ops (this is
     * the exact slice ReduceContract.cpp's matchFold exemption calls out).
     */
    @Test
    public void emptySliceStoresNoMatchMinusOne() {
        Condition greaterThanZero = Conditions.greaterThan(0);
        try (INDArray empty = Nd4j.create(new float[0], new long[]{0})) {
            long[] first = firstIndexReference(empty, greaterThanZero, 0);
            long[] last = lastIndexReference(empty, greaterThanZero, 0);
            assertTrue(Arrays.equals(new long[]{-1}, first),
                    "empty-slice FirstIndex must store -1, got " + Arrays.toString(first));
            assertTrue(Arrays.equals(new long[]{-1}, last),
                    "empty-slice LastIndex must store -1, got " + Arrays.toString(last));
        }
    }

    /** An EMPTY-typed array of `shape`, cast to `dtype` (mirrors {@link #typed(long[], DataType)}
     *  for the zero-element case, where a `long[0]` source has no values to carry the dtype choice). */
    private static INDArray emptyShaped(long[] shape, DataType dtype) {
        INDArray source = Nd4j.create(new float[0], shape);
        if (source.dataType() == dtype) {
            return source;
        }
        try (INDArray ignored = source) {
            return source.castTo(dtype);
        }
    }

    /**
     * {@link #emptySliceStoresNoMatchMinusOne()}'s scalar-output case (x shape [0], reducing its
     * only axis), across every dtype the central row declares. Root cause this pins: the legacy
     * JNI dispatch (NativeOpExecutioner.java's exec(IndexAccumulation, OpContext) on CPU,
     * CudaExecutioner.java's exec(IndexAccumulation)/invoke(...) on CUDA) unconditionally called
     * tadManager.getTADOnlyShapeInfo(x, dimension) before ever checking whether z turned out
     * scalar -- and that TAD lookup throws "Cannot create TADs for empty array"
     * (ConstantTadHelper::tadForDimensions) for an EMPTY x regardless of dtype. Skipping the TAD
     * lookup when x.isEmpty() lets the already-correct native dispatch
     * (IndexReduce&lt;X,Z&gt;::exec, loops/cpu/indexreduce.hpp's own EMPTY-typed branch; the CUDA
     * execIndexReduceScalar path, which never needed TAD info) answer -1 for every dtype.
     */
    @Test
    public void emptySliceStoresNoMatchMinusOneAcrossDeclaredDtypes() {
        Condition greaterThanZero = Conditions.greaterThan(0);
        List<DataType> dtypes = Arrays.asList(DataType.FLOAT, DataType.HALF, DataType.BFLOAT16, DataType.DOUBLE,
                DataType.INT32, DataType.INT64, DataType.INT8, DataType.INT16,
                DataType.UINT8, DataType.UINT16, DataType.UINT32, DataType.UINT64);
        for (DataType dtype : dtypes) {
            String where = "empty-slice no-match (" + dtype + ")";
            try (INDArray empty = emptyShaped(new long[]{0}, dtype)) {
                long[] first = firstIndexReference(empty, greaterThanZero, 0);
                long[] last = lastIndexReference(empty, greaterThanZero, 0);
                assertTrue(Arrays.equals(new long[]{-1}, first),
                        where + ": FirstIndex must store -1, got " + Arrays.toString(first));
                assertTrue(Arrays.equals(new long[]{-1}, last),
                        where + ": LastIndex must store -1, got " + Arrays.toString(last));
            }
        }
    }

    /**
     * The non-scalar arm of the same empty-slice contract: x shape [0, 3] reducing only axis 0
     * leaves z shape [3] (three TADs, each built from the empty axis, so each is itself
     * length-0) -- not a single scalar answer, so this exercises the TAD-count ("numTads")
     * path rather than the scalar short-circuit {@link #emptySliceStoresNoMatchMinusOneAcrossDeclaredDtypes()}
     * covers. Root cause this pins, beyond the Java-level TAD-lookup skip above: the native JNI
     * boundary (NativeOps_execution.cpp's execIndexReduce on CPU, NativeOps_reduce.cu's
     * execIndexReduce on CUDA) ALSO unconditionally built a TAD pack before dispatching, and the
     * CUDA reduce kernel (loops/cuda/indexreduce.cu transform&lt;OpType&gt;) dereferenced the TAD
     * shape/offset pointers before ever checking whether this reduction's own tadLength was zero.
     * Every z slot must still answer -1 per dtype, with no crash building TADs over the empty axis.
     */
    @Test
    public void emptySliceStoresNoMatchMinusOnePerTadAcrossDeclaredDtypes() {
        Condition greaterThanZero = Conditions.greaterThan(0);
        List<DataType> dtypes = Arrays.asList(DataType.FLOAT, DataType.HALF, DataType.BFLOAT16, DataType.DOUBLE,
                DataType.INT32, DataType.INT64, DataType.INT8, DataType.INT16,
                DataType.UINT8, DataType.UINT16, DataType.UINT32, DataType.UINT64);
        long[] expected = new long[]{-1, -1, -1};
        for (DataType dtype : dtypes) {
            String where = "empty-slice per-TAD no-match (" + dtype + ")";
            try (INDArray empty = emptyShaped(new long[]{0, 3}, dtype)) {
                long[] first = firstIndexReference(empty, greaterThanZero, 0);
                long[] last = lastIndexReference(empty, greaterThanZero, 0);
                assertTrue(Arrays.equals(expected, first),
                        where + ": FirstIndex must store -1 per slot, got " + Arrays.toString(first));
                assertTrue(Arrays.equals(expected, last),
                        where + ": LastIndex must store -1 per slot, got " + Arrays.toString(last));
            }
        }
    }

    /** `length` zeros, with `matchIndex` (when >= 0) set to a value the greaterThan(0) condition matches. */
    private static INDArray largeIntegerSlice(int length, long matchIndex, DataType dtype) {
        long[] values = new long[length];
        if (matchIndex >= 0) {
            values[(int) matchIndex] = 5L;
        }
        return typed(values, dtype);
    }

    /**
     * ADR-0154 position-carrier regression: FirstIndex/LastIndex's central
     * expansion (ReduceContract.h's matchPositionProgram) folds the matched
     * element's position via ExprOp::REDUCE_POSITION, always the INT64
     * "position carrier" regardless of this row's own INTEGRAL compute width
     * (the row's compute type is the INPUT's own storage type --
     * reduceIndexIntegerSignature). Before this fix, the map/finalize select's
     * CONST_F sentinel (+/-inf, -1) materialized at that narrow ambient width
     * instead, which the CPU-MLIR/Vulkan/Triton lanes surfaced as an
     * arith.select arm-type MLIR verification failure, and which NVRTC/PTX's
     * plain C/PTX ternary/selp would instead silently narrow (sign/zero-extend
     * an already-saturated value) -- breaking no-match detection and real
     * positions beyond the ambient type's own range (e.g. finalizing to 32767
     * instead of -1, or truncating a real match at 40001). Covers every
     * INTEGER storage width the row declares (I8 I16 I32 I64 U8 U16): a single
     * match, a no-match (-1), a condition with no bound compare scalar
     * (IsFinite's tArgs-free predicate), and -- the exact regression -- a
     * slice longer than INT16_MAX (32767) with no match and with the only
     * match beyond position 40000.
     */
    @Test
    public void firstAndLastIndexPositionCarrierAcrossIntegerDtypesAndLongSlices() {
        Condition greaterThanZero = Conditions.greaterThan(0);
        Condition noTArgCondition = Conditions.isFinite();
        List<DataType> dtypes = Arrays.asList(DataType.INT8, DataType.INT16, DataType.INT32,
                DataType.INT64, DataType.UINT8, DataType.UINT16);
        int longLength = 40005;
        long matchBeyond40000 = 40001L;
        for (DataType dtype : dtypes) {
            String where = "indexreduce position-carrier contract (" + dtype + ")";
            try (INDArray oneMatch = typed(new long[]{0, 0, 5, 0}, dtype);
                 INDArray noMatch = typed(new long[]{0, 0, 0, 0}, dtype);
                 INDArray noTArgAllMatch = typed(new long[]{1, 2, 3}, dtype);
                 INDArray longNoMatch = largeIntegerSlice(longLength, -1, dtype);
                 INDArray longMatchBeyond40000 = largeIntegerSlice(longLength, matchBeyond40000, dtype)) {
                // A single match: both ops agree on position 2.
                assertSameDiffMatchesNativeContract(oneMatch, greaterThanZero,
                        new long[]{2}, new long[]{2}, new long[]{0}, where + " single-match");
                // No element matches: -1 for both ops.
                assertSameDiffMatchesNativeContract(noMatch, greaterThanZero,
                        new long[]{-1}, new long[]{-1}, new long[]{0}, where + " no-match");
                // A condition with no bound compare scalar (tArgs): IsFinite is true for every
                // integer element, so every position matches.
                assertSameDiffMatchesNativeContract(noTArgAllMatch, noTArgCondition,
                        new long[]{0}, new long[]{2}, new long[]{0}, where + " no-tArgs-condition");
                // A slice longer than INT16_MAX with no match: the position carrier must answer
                // -1, never a narrow-type-saturated position.
                assertSameDiffMatchesNativeContract(longNoMatch, greaterThanZero,
                        new long[]{-1}, new long[]{-1}, new long[]{0}, where + " long-slice-no-match");
                // A slice longer than INT16_MAX with the only match beyond index 40000: the
                // position carrier must survive the fold at its own INT64 width.
                assertSameDiffMatchesNativeContract(longMatchBeyond40000, greaterThanZero,
                        new long[]{matchBeyond40000}, new long[]{matchBeyond40000}, new long[]{0},
                        where + " long-slice-match-beyond-40000");
            }
        }
    }

    static Stream<Arguments> positionCarrierLaneCases() {
        List<DataType> dtypes = Arrays.asList(DataType.INT8, DataType.INT16, DataType.INT32,
                DataType.INT64, DataType.UINT8, DataType.UINT16);
        return Stream.of(POSITION_CARRIER_LANES)
                .flatMap(lane -> dtypes.stream().map(dtype -> Arguments.of(lane, dtype)));
    }

    /**
     * The same ADR-0154 position-carrier contract as
     * {@link #firstAndLastIndexPositionCarrierAcrossIntegerDtypesAndLongSlices()}, but pinned to
     * each lane the map/finalize select's sentinel actually compiles through
     * (CpuKernelExprLane.cpp's arith.select, TritonKernelExprLane.cpp's tensor select,
     * SpirvExprLane.h's Vulkan select, NvrtcKernelExprLane.h's CUDA C ternary, and
     * PtxKernelExprLane.h's selp/setp text). The no-lane overload's default AUTO resolution never
     * guarantees a compiled lane runs at all, so it would have passed even before the fix if AUTO
     * picked a path that never reaches these statements; forcing each lane here is what actually
     * exercises the typing this packet fixed. Every assumeTrue-gated lane must still agree with
     * the native executor on a single match, a no-match, and a slice longer than INT16_MAX with
     * the only match beyond position 40000.
     */
    @ParameterizedTest(name = "{0}-{1}-position-carrier")
    @MethodSource("positionCarrierLaneCases")
    public void firstAndLastIndexPositionCarrierAcrossLanes(LaneUnderTest lane, DataType dtype) {
        lane.requireRunnable();
        Condition greaterThanZero = Conditions.greaterThan(0);
        int longLength = 40005;
        long matchBeyond40000 = 40001L;
        String where = "indexreduce position-carrier lane contract (" + lane + "/" + dtype + ")";
        Runnable restoreLane = lane.applyEnvironment();
        try (INDArray oneMatch = typed(new long[]{0, 0, 5, 0}, dtype);
             INDArray noMatch = typed(new long[]{0, 0, 0, 0}, dtype);
             INDArray longNoMatch = largeIntegerSlice(longLength, -1, dtype);
             INDArray longMatchBeyond40000 = largeIntegerSlice(longLength, matchBeyond40000, dtype)) {
            // A single match: both ops agree on position 2.
            assertSameDiffMatchesNativeContract(lane, oneMatch, greaterThanZero,
                    new long[]{2}, new long[]{2}, new long[]{0}, where + " single-match");
            // No element matches: -1 for both ops.
            assertSameDiffMatchesNativeContract(lane, noMatch, greaterThanZero,
                    new long[]{-1}, new long[]{-1}, new long[]{0}, where + " no-match");
            // A slice longer than INT16_MAX with no match: the position carrier must answer -1,
            // never a narrow-type-saturated position.
            assertSameDiffMatchesNativeContract(lane, longNoMatch, greaterThanZero,
                    new long[]{-1}, new long[]{-1}, new long[]{0}, where + " long-slice-no-match");
            // A slice longer than INT16_MAX with the only match beyond index 40000: the position
            // carrier must survive the fold at its own INT64 width.
            assertSameDiffMatchesNativeContract(lane, longMatchBeyond40000, greaterThanZero,
                    new long[]{matchBeyond40000}, new long[]{matchBeyond40000}, new long[]{0},
                    where + " long-slice-match-beyond-40000");
        } finally {
            restoreLane.run();
        }
    }

    private static List<String[]> parseCoverageCells(String report) {
        List<String[]> cells = new ArrayList<>();
        Matcher m = COVERAGE_CELL.matcher(report);
        while (m.find()) cells.add(new String[]{m.group(1), m.group(2), m.group(3), m.group(4)});
        return cells;
    }

    /**
     * Strict post-hunk gate: cpu_mlir answers BOTH match rows CENTRAL_TYPED_ADMISSION
     * for all 12 declared dtypes -- the 24 baseline DECLINE cells
     * (catalog-report.txt 16338-16499) with cause TEMPLATE:REDUCE:MIN /
     * TEMPLATE:REDUCE:MAX and reason "... kernelspec: ExprOp without an arity"
     * must be gone. Fails naming every still-declined cell, never bypassing
     * admission.
     */
    @Test
    public void cpuMlirLaneCentrallyAdmitsFirstAndLastIndexEveryDeclaredDtype() {
        assumeTrue(Nd4j.getEnvironment().isCPU(),
                "cpu_mlir is the CPU artifact's lane; this fixture qualifies nd4j-native only");
        NativeOps nativeOps = Nd4j.getNativeOps();
        String report = nativeOps.kernelSpecRowSweepReport(FIRST_ROW + "," + LAST_ROW);
        // This fixture qualifies the CPU-only artifact: cpu_mlir (CpuKernelExprLane +
        // MlirCpuGraphBackend) registers only under nd4j-native. A missing lane is a setup
        // failure, never a silent pass.
        assertTrue(laneRegisteredIn(report),
                "the cpu_mlir lane must be registered: this fixture qualifies the CPU-only "
                        + "nd4j-native artifact (run with -Dbackend.artifactId=nd4j-native); a "
                        + "non-CPU artifact registers no cpu_mlir lane and there is nothing to "
                        + "admit:\n" + report);

        Map<String, String> verdicts = new LinkedHashMap<>();
        for (String[] cell : parseCoverageCells(report)) {
            if (!CPU_MLIR_ENGINE.equals(cell[0])) continue;
            boolean isMatchRow = FIRST_ROW.equals(cell[1]) || LAST_ROW.equals(cell[1]);
            if (isMatchRow) verdicts.put(cell[1] + " " + cell[2], cell[3]);
        }

        List<String> problems = new ArrayList<>();
        for (String row : new String[]{FIRST_ROW, LAST_ROW}) {
            for (String dtype : COVERAGE_DTYPES) {
                String verdict = verdicts.get(row + " " + dtype);
                if (verdict == null) {
                    problems.add(row + " " + dtype + ": no COVERAGE cell at all");
                } else if (!"CENTRAL_TYPED_ADMISSION".equals(verdict)) {
                    problems.add(row + " " + dtype + ": " + verdict);
                }
            }
        }
        assertTrue(problems.isEmpty(),
                "cpu_mlir must centrally admit both indexreduce match rows for every declared dtype "
                        + "(the 24 baseline cells declined with 'kernelspec: ExprOp without an arity' "
                        + "through copySubtreeInto's arity-driven rebuild): " + problems + "\n" + report);
    }

    /**
     * Compiled-origin audit through the EXISTING CPU_MLIR harness: a real
     * production graph holding firstIndex AND lastIndex compiles under DSP,
     * every segment's compiled backend is the MLIR CPU JIT lane, the compiled
     * lane actually executed, the numbers match the pinned contract, and the
     * coverage report separately witnesses the F32 generation -- never a
     * plain-native execution as compiled proof.
     */
    @Test
    public void cpuMlirLaneOriginAuditsCompiledFirstAndLastIndexReduction() {
        assumeTrue(Nd4j.getEnvironment().isCPU(),
                "cpu_mlir is the CPU artifact's lane; this fixture qualifies nd4j-native only");
        NativeOps nativeOps = Nd4j.getNativeOps();
        String report = nativeOps.kernelSpecCatalogInventoryReport();
        // Same CPU-only gate as the admission test above: a missing lane is a setup failure,
        // never a silent pass.
        assertTrue(laneRegisteredIn(report),
                "the cpu_mlir lane must be registered: this fixture qualifies the CPU-only "
                        + "nd4j-native artifact (run with -Dbackend.artifactId=nd4j-native); a "
                        + "non-CPU artifact registers no cpu_mlir lane and there is nothing to "
                        + "audit:\n" + report);

        LaneUnderTest lane = LaneUnderTest.CPU_MLIR;
        boolean previousPlanEnabled = InferenceSession.isDynamicShapePlanEnabled();
        Runnable restoreEnvironment = lane.applyEnvironment();
        try (SameDiff sd = SameDiff.create();
             INDArray input = Nd4j.createFromArray(0.0f, 3.0f, 0.0f, 3.0f, 0.0f)) {
            InferenceSession.setDynamicShapePlanEnabled(true);
            SDVariable x = sd.placeHolder("x", DataType.FLOAT, 5);
            Condition greaterThanZero = Conditions.greaterThan(0);
            sd.math().firstIndex("first", x, greaterThanZero, 0);
            sd.math().lastIndex("last", x, greaterThanZero, 0);
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);
            Map<String, INDArray> feeds = Collections.singletonMap("x", input);
            sd.output(feeds, "first", "last");
            DspHandle handle = sd.dsp();
            DspPlanCompilation.requireCompiled(handle, lane.name());
            String backend = CPU_MLIR_BACKEND;
            handle.setBackendPriority(backend);
            assertTrue(handle.availableBackends().contains(backend), handle.availableBackends().toString());
            for (int i = 0; i < handle.numSegments(); ++i) {
                BackendPlanManager.setSegmentBackendOverride(handle.getNativePlanHandle(), i, backend);
                handle.invalidateSegmentCache(i);
            }
            Map<String, INDArray> actual = DspPlanCompilation.executeUntilLaneExecuted(handle,
                    () -> sd.output(feeds, "first", "last"), lane.name());
            assertEquals(1L, actual.get("first").getLong(0), "compiled FirstIndex position");
            assertEquals(3L, actual.get("last").getLong(0), "compiled LastIndex position");
            for (int i = 0; i < handle.numSegments(); ++i)
                assertTrue(handle.segmentCompiledBackend(i).contains(CPU_MLIR_SEGMENT_TAG),
                        "segment " + i + " must have compiled in the " + backend + " lane: "
                                + handle.segmentCompilationAudit(i));

            // COVERAGE_OBSERVED <engine> <identity> <dtype> <row> <generated> <compiled>
            // <executed> <cached> ... (KernelLaneCoverage.cpp): the row name is field 4, the
            // generation witness field 5, the execution witness field 7. BOTH match rows must be
            // witnessed as generated AND executed -- an OR over the two rows (or over the stage
            // flags) would let one missing row slip through as a fake pass.
            String refreshed = KernelSpecContract.observedCoverageReport();
            boolean firstGenerated = false;
            boolean lastGenerated = false;
            boolean firstExecuted = false;
            boolean lastExecuted = false;
            for (String line : refreshed.split("\n")) {
                if (!line.startsWith("COVERAGE_OBSERVED " + CPU_MLIR_ENGINE + " ")) continue;
                String[] fields = line.split(" ");
                if (fields.length < 9 || !"F32".equals(fields[3])) continue;
                boolean generated = "1".equals(fields[5]);
                boolean executed = "1".equals(fields[7]);
                if (FIRST_ROW.equals(fields[4])) {
                    firstGenerated |= generated;
                    firstExecuted |= executed;
                } else if (LAST_ROW.equals(fields[4])) {
                    lastGenerated |= generated;
                    lastExecuted |= executed;
                }
            }
            assertTrue(firstGenerated && lastGenerated,
                    "actual F32 generation must be witnessed for BOTH " + FIRST_ROW + " and " + LAST_ROW
                            + " separately from admission:\n" + refreshed);
            assertTrue(firstExecuted && lastExecuted,
                    "actual F32 execution must be witnessed for BOTH " + FIRST_ROW + " and " + LAST_ROW
                            + " in the compiled " + backend + " lane:\n" + refreshed);
        } finally {
            restoreEnvironment.run();
            InferenceSession.setDynamicShapePlanEnabled(previousPlanEnabled);
        }
    }
}
