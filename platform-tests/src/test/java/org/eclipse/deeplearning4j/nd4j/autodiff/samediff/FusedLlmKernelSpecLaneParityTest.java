/*
 * SPDX-License-Identifier: Apache-2.0
 */
package org.eclipse.deeplearning4j.nd4j.autodiff.samediff;

import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.diagnostics.DspDiagnostics;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.api.ops.contract.KernelSpecContract;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.shade.guava.primitives.Doubles;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.EnumSet;
import java.util.LinkedHashMap;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.TreeSet;
import java.util.function.Supplier;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * Shared-row parity with an emission requirement, including mutable KV arguments.
 *
 * <p>Every graph here selects its lane the way the shared harness does: the lane's own
 * {@link LaneUnderTest#mode} first (a forced-mode lane -- Triton, MLX, oneDNN Graph -- is selected by
 * that mode alone and {@link LaneUnderTest#selectForPlan} pins nothing for it), then
 * {@code selectForPlan} after the first execution for a lane that runs under AUTO. Each also applies
 * {@link LaneUnderTest#applyEnvironment}: Triton's default compile scope runs DATA_MOVEMENT and
 * FUSED_ATTENTION sections native-ordered, so without it the row under test never reaches the emitter.
 */
class FusedLlmKernelSpecLaneParityTest {
    private static final Set<String> ROWS = new LinkedHashSet<>(Arrays.asList(
            "swiglu", "geglu", "reglu", "fused_gemm_swiglu", "fused_elementwise_chain",
            "kv_cache_update", "kv_scatter", "kv_scatter_dynamic", "apply_alibi",
            "sampling_penalties", "vision_embedding_merge"));
    private static final Set<LaneUnderTest> LOWERING_LANES = EnumSet.of(
            LaneUnderTest.CPU_MLIR, LaneUnderTest.TRITON, LaneUnderTest.VULKAN);
    private static final Set<LaneUnderTest> MUTABLE_LANES = EnumSet.of(
            LaneUnderTest.CPU_MLIR, LaneUnderTest.TRITON, LaneUnderTest.VULKAN,
            LaneUnderTest.MLX, LaneUnderTest.OPENVINO);
    private static final List<DataType> FLOAT_STORAGE = Arrays.asList(
            DataType.FLOAT, DataType.DOUBLE, DataType.HALF, DataType.BFLOAT16);
    /** kv_scatter_dynamic moves its cache in any storage type (its descriptor allows every input type).
     *  Package-visible: {@link KernelSpecDataMovementCoverageTest} sweeps the same grid on every lane. */
    static final List<DataType> MOVED_STORAGE = Arrays.asList(
            DataType.FLOAT, DataType.DOUBLE, DataType.HALF, DataType.BFLOAT16,
            DataType.BYTE, DataType.UBYTE, DataType.SHORT, DataType.UINT16,
            DataType.INT, DataType.UINT32, DataType.LONG, DataType.UINT64, DataType.BOOL);

    static Stream<Object[]> rowCases() {
        Map<String, Set<DataType>> dtypes = new LinkedHashMap<>();
        // Mutable KV status is caller-owned state, checked with initialized buffers below.
        for (String row : ROWS)
            if (!row.equals("kv_scatter_dynamic")) dtypes.put(row, EnumSet.allOf(DataType.class));
        Set<LaneUnderTest> lanes = new TreeSet<>();
        for (LaneUnderTest lane : LOWERING_LANES) if (lane.available()) lanes.add(lane);
        return strictCases(dtypes, lanes);
    }

    static Stream<Object[]> wholeTensorGateCases() {
        Map<String, Set<DataType>> dtypes = new LinkedHashMap<>();
        for (String row : Arrays.asList("swiglu", "geglu", "reglu", "fused_gemm_swiglu",
                "fused_elementwise_chain", "kv_cache_update", "kv_scatter"))
            dtypes.put(row, EnumSet.of(DataType.FLOAT, DataType.HALF, DataType.BFLOAT16));
        Set<LaneUnderTest> lanes = new TreeSet<>();
        for (LaneUnderTest lane : Arrays.asList(LaneUnderTest.MLX, LaneUnderTest.OPENVINO))
            if (lane.available()) lanes.add(lane);
        Set<LaneUnderTest> oneDnn = LaneUnderTest.ONEDNN_GRAPH.available()
                ? EnumSet.of(LaneUnderTest.ONEDNN_GRAPH) : Collections.emptySet();
        return Stream.concat(strictCases(dtypes, lanes), strictCases(Collections.singletonMap(
                "fused_elementwise_chain", EnumSet.of(DataType.FLOAT)), oneDnn));
    }

    private static Stream<Object[]> strictCases(Map<String, Set<DataType>> dtypes, Set<LaneUnderTest> lanes) {
        // The declared rows' own COVERAGE_EXPECTED lines, from the row sweep of exactly these rows: it refuses an alias
        // or an unregistered name, and renders the expected census keys the full coverage report does.
        String report = Nd4j.getNativeOps().kernelSpecRowSweepReport(String.join(",", dtypes.keySet()));
        assertTrue(!report.startsWith("ROW_SWEEP_ERROR"), report);
        for (String row : dtypes.keySet())
            assertTrue(report.contains("COVERAGE_EXPECTED " + row + " "), "Missing declared row: " + row);
        // Coverage is row-level (ADR-0168, "Acceptance and coverage"): each lane must implement each
        // row, i.e. compile some call of it. Every call a lane takes is then proven against native
        // by the shared parity case; a call it does not take runs the native op and is no case.
        List<Object[]> implemented = new ArrayList<>();
        for (LaneUnderTest lane : lanes) {
            for (Map.Entry<String, Set<DataType>> row : dtypes.entrySet()) {
                String label = lane.name() + "/" + row.getKey() + "/IMPLEMENTED";
                implemented.add(new Object[] {label, (Runnable) () -> {
                    boolean compiles = false;
                    for (DataType dtype : row.getValue())
                        compiles |= KernelSpecContract.admits(row.getKey(), lane.coverageEngineName, dtype);
                    assertTrue(compiles, label + ": the lane compiles no call of this row ("
                            + lane.coverageCause(row.getKey(), DataType.FLOAT) + ")");
                }});
            }
        }
        return Stream.concat(implemented.stream(),
                KernelSpecLaneRowParityTest.primitiveConformanceCases(dtypes, lanes));
    }

    /** A call the lane does not take runs the native op (ADR-0168, "Acceptance and coverage"): the
     *  case is skipped, never failed, and no dtype is required of any lane. Package-visible for
     *  {@link KernelSpecDataMovementCoverageTest}. */
    static void assumeTaken(LaneUnderTest lane, String row, DataType dtype, String context) {
        assumeTrue(KernelSpecContract.admits(row, lane.coverageEngineName, dtype),
                context + ": the lane does not take this call, the native op runs it ("
                        + lane.coverageCause(row, dtype) + ")");
    }

    /**
     * The decline proof after the first, compiling call. The lane was pinned before that call
     * ({@link LaneUnderTest#pinBeforeFirstCompile}); a segment it declines fails with the lane's own reason.
     */
    private static void selectLane(LaneUnderTest lane, SameDiff sd, String context) {
        List<String> declines = lane.selectForPlan(sd.dsp(), context);
        assertTrue(declines.isEmpty(), context + ": the lane declined a pinned segment: " + declines);
    }

    /**
     * {@code call} under {@code pin} (null for the native plan slot, which is not pinned): a failure naming another
     * op's pinned rule is that op's red on this lane, not {@code rowOp}'s ({@link LaneUnderTest.LanePin#attributed}).
     */
    private static <T> T underPin(LaneUnderTest.LanePin pin, String rowOp, String context, Supplier<T> call) {
        try {
            return call.get();
        } catch (RuntimeException failure) {
            if (pin == null) throw failure;
            throw pin.attributed(failure, LaneUnderTest.declarableRoutingKey(rowOp), context);
        }
    }

    @ParameterizedTest(name = "{0}")
    @MethodSource("rowCases")
    void declaredRowDtypeEmitsAndMatchesNative(String label, Runnable parity) {
        parity.run();
    }

    @ParameterizedTest(name = "{0}")
    @MethodSource("wholeTensorGateCases")
    void wholeTensorProgramsMatchNative(String label, Runnable parity) {
        parity.run();
    }

    static Stream<Arguments> mutableCacheCases() {
        return MUTABLE_LANES.stream().filter(LaneUnderTest::available).flatMap(lane ->
                FLOAT_STORAGE.stream().map(dtype -> Arguments.of(lane, dtype)));
    }

    static Stream<Arguments> dynamicCacheCases() {
        return MUTABLE_LANES.stream().filter(LaneUnderTest::available).flatMap(lane ->
                MOVED_STORAGE.stream().map(dtype -> Arguments.of(lane, dtype)));
    }

    /** The position changes while shapes stay fixed; the first error record must remain sticky. */
    @ParameterizedTest(name = "{0}/{1}")
    @MethodSource("dynamicCacheCases")
    void mutableCacheAndStickyStatusMatchNative(LaneUnderTest lane, DataType dtype) {
        String context = lane + "/kv_scatter_dynamic/" + dtype;
        assumeTaken(lane, "kv_scatter_dynamic", dtype, context);
        stickyStatusMatchesNative(lane, dtype, true, context);
    }

    static Stream<Arguments> nativePlanSlotCases() {
        return MOVED_STORAGE.stream().map(Arguments::of);
    }

    /**
     * The present rows of a [1, 2, 3, 3] group. The row a scatter moves (sequence index 2 of each
     * head) holds, for an integer storage, its extreme bit patterns -- all ones, the sign bit alone,
     * every bit below it -- and for BOOL both values, so a lane that moves the cache through a wider
     * or a narrower type than the stored one differs from native.
     */
    private static INDArray presentRows(DataType dtype) {
        return presentRows(dtype, 2, 3, 3);
    }

    /** {@link #presentRows(DataType)} for a [1, heads, steps, dim] group: the moved row is the last step. */
    private static INDArray presentRows(DataType dtype, int heads, int steps, int dim) {
        int count = heads * steps * dim;
        if (dtype.isFPType())
            return Nd4j.linspace(1, count, count, DataType.DOUBLE).castTo(dtype).reshape(1, heads, steps, dim);
        long[] values = new long[count];
        for (int i = 0; i < values.length; ++i) values[i] = dtype == DataType.BOOL ? i % 2 : i + 1;
        long signBit = 1L << (8 * dtype.width() - 1);
        long[] moved = dtype == DataType.BOOL ? new long[] {1, 0, 1, 0, 0, 1}
                : new long[] {-1L, signBit, signBit - 1, 0L, 1L, 0x5A5A5A5A5A5A5A5AL};
        for (int head = 0; head < heads; ++head)
            for (int column = 0; column < dim; ++column)
                values[(head * steps + steps - 1) * dim + column] = moved[(head * dim + column) % moved.length];
        return Nd4j.createFromArray(values).castTo(dtype).reshape(1, heads, steps, dim);
    }

    /**
     * The same record when the native op executes the plan slot. Triton's default compile scope runs a
     * DATA_MOVEMENT section native-ordered (ADR-0136), so without {@link LaneUnderTest#applyEnvironment}
     * the plan hands kv_scatter_dynamic its own output array on every execution. The op declares
     * OP_TRAIT_RETAINED_OUTPUT, so the plan does not zero that array between executions and the first
     * failure stays, as it does on a lane that compiles the row.
     */
    @ParameterizedTest(name = "{0}")
    @MethodSource("nativePlanSlotCases")
    void stickyStatusIsRetainedByNativePlanSlot(DataType dtype) {
        LaneUnderTest lane = LaneUnderTest.TRITON;
        lane.requireRunnable();
        stickyStatusMatchesNative(lane, dtype, false, lane + "/kv_scatter_dynamic/native-plan-slot/" + dtype);
    }

    /**
     * {@code compiled}: the lane's environment is applied and the row must be emitted in the lane.
     *
     * <p>The cache holds five steps and a scatter writes one row at the position, so a position
     * outside {@code [0, 5)} writes nothing and records a failure
     * ({@code kv_scatter.h}, "Status record"). The sequence scatters eight times at {@code 2}, once
     * at {@code 3}, then at {@code 5} (the first failure), {@code 1} and {@code -1} (a second
     * failure). The first failure writes the status record -- FLOAT32 words that hold int32 bit
     * patterns, so the code {@code 1} is a denormal float -- and every later step must leave it as
     * it is. A lane that reads a stored word as a number instead of as bits (a denormal read as
     * zero, an integer converted to a float and back) overwrites the record at the second failure
     * or writes different words, and every status byte is compared with native at every step. The
     * native record must end non-zero: a sequence that never failed would leave every word zero and
     * pass on a lane that mishandles a non-zero one.
     *
     * <p>Package-visible for {@link KernelSpecDataMovementCoverageTest}.
     */
    static void stickyStatusMatchesNative(LaneUnderTest lane, DataType dtype, boolean compiled,
                                          String context) {
        INDArray cache = Nd4j.zeros(dtype, 1, 2, 5, 3);
        INDArray referenceCache = cache.dup();
        INDArray present = presentRows(dtype);
        INDArray referenceStatus = Nd4j.zeros(DataType.FLOAT, 5);
        Runnable restoreEnvironment = compiled ? lane.applyEnvironment() : () -> { };
        LaneUnderTest.LanePin pin = null;
        DspDiagnostics.clear();
        try (DspDiagnostics.Scope diagnostics = DspDiagnostics.scope(
                DspDiagnostics.COMPILE | DspDiagnostics.BACKEND | DspDiagnostics.GRAPH_REPLAY);
             SameDiff sd = SameDiff.create()) {
            SDVariable cached = sd.placeHolder("cache", dtype, 1, 2, 5, 3);
            SDVariable fresh = sd.placeHolder("present", dtype, 1, 2, 3, 3);
            SDVariable position = sd.placeHolder("position", DataType.LONG, 1);
            DynamicCustomOp scatter = new DynamicCustomOp("kv_scatter_dynamic", sd,
                    new SDVariable[] {cached, fresh, position}, false) {
                @Override
                public List<DataType> calculateOutputDataTypes(List<DataType> inputTypes) {
                    return Collections.singletonList(DataType.FLOAT);
                }
            };
            scatter.addIArgument(0);
            // The status record is the op's output, so the plan allocates and keeps it: an op output
            // (an ARRAY variable) takes no caller array.
            SDVariable status = scatter.outputVariables()[0];
            sd.setGraphExecutionMode(lane.mode);
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);
            // A compiled case is pinned before its first, compiling call (LaneUnderTest#pinBeforeFirstCompile).
            pin = compiled ? lane.pinBeforeFirstCompile(sd, context) : null;
            long[] positions = {2, 2, 2, 2, 2, 2, 2, 2, 3, 5, 1, -1};
            for (int step = 0; step < positions.length; ++step) {
                INDArray cursor = Nd4j.createFromArray(positions[step]);
                Nd4j.exec(DynamicCustomOp.builder("kv_scatter_dynamic")
                        .addInputs(referenceCache, present, cursor)
                        .addOutputs(referenceStatus).addIntegerArguments(0).build());
                Map<String, INDArray> feeds = new LinkedHashMap<>();
                feeds.put("cache", cache);
                feeds.put("present", present);
                feeds.put("position", cursor);
                INDArray actual = underPin(pin, "kv_scatter_dynamic", context,
                        () -> sd.output(feeds, status.name()).get(status.name()));
                if (step == 0 && compiled)
                    selectLane(lane, sd, context);
                KernelCatalogComparison.assertBitExact(context + " cache at step " + step, referenceCache, cache);
                // Every stored bit: an equality that reads the elements as doubles cannot tell two
                // 64-bit integers apart beyond 2^53.
                assertArrayEquals(referenceCache.data().asBytes(), cache.data().asBytes(),
                        context + " cache bytes at step " + step);
                assertArrayEquals(referenceStatus.data().asBytes(), actual.data().asBytes(),
                        context + " status at step " + step);
            }
            boolean failureRecorded = false;
            for (byte word : referenceStatus.data().asBytes()) failureRecorded |= word != 0;
            assertTrue(failureRecorded, context + ": native recorded no failure for the position sequence, so no "
                    + "step compared a non-zero status record");
            if (compiled)
                lane.assertEmittedInLane(sd.dsp(), "kv_scatter_dynamic", DspDiagnostics.getJsonReport(), context);
        } finally {
            if (pin != null) pin.close();
            restoreEnvironment.run();
        }
    }

    static Stream<Arguments> mixedGroupCases() {
        List<DataType[]> pairs = Arrays.asList(
                new DataType[] {DataType.FLOAT, DataType.HALF}, new DataType[] {DataType.HALF, DataType.INT},
                new DataType[] {DataType.LONG, DataType.FLOAT}, new DataType[] {DataType.BYTE, DataType.BOOL});
        List<Arguments> cases = new ArrayList<>();
        for (DataType[] pair : pairs) {
            cases.add(Arguments.of(LaneUnderTest.TRITON, pair[0], pair[1], false));
            for (LaneUnderTest lane : MUTABLE_LANES) cases.add(Arguments.of(lane, pair[0], pair[1], true));
        }
        return cases.stream();
    }

    /**
     * Two cache groups of different storage types in one call. The op requires one type within a
     * group, not across groups, and every group reads the one shared position. With
     * {@code compiled} false the native op executes the plan slot; otherwise the lane must compile
     * the call. Both caches and the status record are compared with native on every stored byte.
     */
    @ParameterizedTest(name = "{0}/{1}+{2}/compiled={3}")
    @MethodSource("mixedGroupCases")
    void cacheGroupsOfDifferentStorageMatchNative(LaneUnderTest lane, DataType first, DataType second,
                                                  boolean compiled) {
        String context = lane + "/kv_scatter_dynamic/" + first + "+" + second
                + (compiled ? "" : "/native-plan-slot");
        lane.requireRunnable();
        if (compiled) {
            assumeTaken(lane, "kv_scatter_dynamic", first, context);
            assumeTaken(lane, "kv_scatter_dynamic", second, context);
        }
        DataType[] types = {first, second};
        long[][] cacheShapes = {{1, 2, 5, 3}, {1, 1, 5, 2}};
        INDArray[] cache = {Nd4j.zeros(first, cacheShapes[0]), Nd4j.zeros(second, cacheShapes[1])};
        INDArray[] referenceCache = {cache[0].dup(), cache[1].dup()};
        INDArray[] present = {presentRows(first, 2, 3, 3), presentRows(second, 1, 2, 2)};
        INDArray referenceStatus = Nd4j.zeros(DataType.FLOAT, 5);
        Runnable restoreEnvironment = compiled ? lane.applyEnvironment() : () -> { };
        LaneUnderTest.LanePin pin = null;
        DspDiagnostics.clear();
        try (DspDiagnostics.Scope diagnostics = DspDiagnostics.scope(
                DspDiagnostics.COMPILE | DspDiagnostics.BACKEND | DspDiagnostics.GRAPH_REPLAY);
             SameDiff sd = SameDiff.create()) {
            SDVariable position = sd.placeHolder("position", DataType.LONG, 1);
            SDVariable[] inputs = new SDVariable[6];
            for (int group = 0; group < 2; ++group) {
                inputs[3 * group] = sd.placeHolder("cache" + group, types[group], cacheShapes[group]);
                inputs[3 * group + 1] = sd.placeHolder("present" + group, types[group], present[group].shape());
                inputs[3 * group + 2] = position;
            }
            DynamicCustomOp scatter = new DynamicCustomOp("kv_scatter_dynamic", sd, inputs, false) {
                @Override
                public List<DataType> calculateOutputDataTypes(List<DataType> inputTypes) {
                    return Collections.singletonList(DataType.FLOAT);
                }
            };
            scatter.addIArgument(0);
            SDVariable status = scatter.outputVariables()[0];
            sd.setGraphExecutionMode(lane.mode);
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);
            // A compiled case is pinned before its first, compiling call (LaneUnderTest#pinBeforeFirstCompile).
            pin = compiled ? lane.pinBeforeFirstCompile(sd, context) : null;
            long[] positions = {2, 2, 4, 0, 3, 5, 1, -1};
            for (int step = 0; step < positions.length; ++step) {
                INDArray cursor = Nd4j.createFromArray(positions[step]);
                Nd4j.exec(DynamicCustomOp.builder("kv_scatter_dynamic")
                        .addInputs(referenceCache[0], present[0], cursor, referenceCache[1], present[1], cursor)
                        .addOutputs(referenceStatus).addIntegerArguments(0).build());
                Map<String, INDArray> feeds = new LinkedHashMap<>();
                for (int group = 0; group < 2; ++group) {
                    feeds.put("cache" + group, cache[group]);
                    feeds.put("present" + group, present[group]);
                }
                feeds.put("position", cursor);
                INDArray actual = underPin(pin, "kv_scatter_dynamic", context,
                        () -> sd.output(feeds, status.name()).get(status.name()));
                if (step == 0 && compiled)
                    selectLane(lane, sd, context);
                for (int group = 0; group < 2; ++group)
                    assertArrayEquals(referenceCache[group].data().asBytes(), cache[group].data().asBytes(),
                            context + " cache " + group + " bytes at step " + step);
                assertArrayEquals(referenceStatus.data().asBytes(), actual.data().asBytes(),
                        context + " status at step " + step);
            }
            if (compiled)
                lane.assertEmittedInLane(sd.dsp(), "kv_scatter_dynamic", DspDiagnostics.getJsonReport(), context);
        } finally {
            if (pin != null) pin.close();
            restoreEnvironment.run();
        }
    }

    @ParameterizedTest(name = "{0}/{1}")
    @MethodSource("mutableCacheCases")
    void batchedScatterPublishesEveryStaticInput(LaneUnderTest lane, DataType dtype) {
        String context = lane + "/kv_scatter/batched/" + dtype;
        assumeTaken(lane, "kv_scatter", dtype, context);
        // kv_scatter's census cell is its single-pair call, which writes only the output. The batched
        // call writes every static input in place, the primitive kv_scatter_dynamic's cell answers for:
        // a lane without it (MLX and OpenVINO: "this lane has no storeInputTensor") runs the native op.
        assumeTaken(lane, "kv_scatter_dynamic", dtype, context);
        INDArray first = Nd4j.zeros(dtype, 1, 2, 5, 3);
        INDArray second = Nd4j.zeros(dtype, 1, 1, 7, 2);
        INDArray firstReference = first.dup();
        INDArray secondReference = second.dup();
        INDArray firstPresent = Nd4j.linspace(1, 18, 18, DataType.DOUBLE).castTo(dtype).reshape(1, 2, 3, 3);
        INDArray secondPresent = Nd4j.linspace(31, 38, 8, DataType.DOUBLE).castTo(dtype).reshape(1, 1, 4, 2);
        Runnable restoreEnvironment = lane.applyEnvironment();
        LaneUnderTest.LanePin pin = null;
        DspDiagnostics.clear();
        try (DspDiagnostics.Scope diagnostics = DspDiagnostics.scope(
                DspDiagnostics.COMPILE | DspDiagnostics.BACKEND | DspDiagnostics.GRAPH_REPLAY);
             SameDiff sd = SameDiff.create()) {
            SDVariable cache0 = sd.placeHolder("cache0", dtype, 1, 2, 5, 3);
            SDVariable fresh0 = sd.placeHolder("fresh0", dtype, 1, 2, 3, 3);
            SDVariable cache1 = sd.placeHolder("cache1", dtype, 1, 1, 7, 2);
            SDVariable fresh1 = sd.placeHolder("fresh1", dtype, 1, 1, 4, 2);
            DynamicCustomOp scatter = new DynamicCustomOp("kv_scatter", sd,
                    new SDVariable[] {cache0, fresh0, cache1, fresh1}, false) {
                @Override
                public List<DataType> calculateOutputDataTypes(List<DataType> inputTypes) {
                    return Collections.singletonList(dtype);
                }
            };
            scatter.addIArgument(2);
            SDVariable output = scatter.outputVariables()[0];
            sd.setGraphExecutionMode(lane.mode);
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);
            Map<String, INDArray> feeds = new LinkedHashMap<>();
            feeds.put("cache0", first);
            feeds.put("fresh0", firstPresent);
            feeds.put("cache1", second);
            feeds.put("fresh1", secondPresent);
            pin = lane.pinBeforeFirstCompile(sd, context);
            for (int step = 0; step < 12; ++step) {
                firstPresent.addi(1);
                secondPresent.addi(3);
                Nd4j.exec(DynamicCustomOp.builder("kv_scatter")
                        .addInputs(firstReference, firstPresent, secondReference, secondPresent)
                        .addOutputs(firstReference).addIntegerArguments(2).build());
                INDArray actual = underPin(pin, "kv_scatter", context,
                        () -> sd.output(feeds, output.name()).get(output.name()));
                if (step == 0) selectLane(lane, sd, context);
                KernelCatalogComparison.assertBitExact(context + " output at step " + step, firstReference, actual);
                KernelCatalogComparison.assertBitExact(context + " first cache at step " + step, firstReference, first);
                KernelCatalogComparison.assertBitExact(context + " second cache at step " + step, secondReference, second);
            }
            lane.assertEmittedInLane(sd.dsp(), "kv_scatter", DspDiagnostics.getJsonReport(), context);
        } finally {
            if (pin != null) pin.close();
            restoreEnvironment.run();
        }
    }

    static Stream<Arguments> mixedVisionCases() {
        return MUTABLE_LANES.stream().filter(LaneUnderTest::available).flatMap(lane ->
                FLOAT_STORAGE.stream().flatMap(text -> FLOAT_STORAGE.stream().flatMap(vision ->
                        Stream.of(DataType.LONG, DataType.UINT64)
                                .map(index -> Arguments.of(lane, text, vision, index)))));
    }

    @ParameterizedTest(name = "{0}/{1}/{2}/{3}")
    @MethodSource("mixedVisionCases")
    void visionMergeKeepsFullWidthTokenIds(LaneUnderTest lane, DataType dtype, DataType visionType,
                                         DataType indexType) {
        String context = lane + "/vision_embedding_merge/" + dtype + "/" + visionType + "/" + indexType;
        assumeTaken(lane, "vision_embedding_merge", dtype, context);
        long target = (1L << 53) + 1;
        INDArray text = Nd4j.linspace(1, 15, 15, DataType.DOUBLE).castTo(dtype).reshape(1, 5, 3);
        INDArray vision = Nd4j.createFromArray(1.0004882812500002, -1.0039062500000002,
                0.3333333333333333, 65504.5, -0.00000002980232239, 3.141592653589793)
                .castTo(visionType).reshape(1, 2, 3);
        INDArray ids = Nd4j.createFromArray(target - 1, target, 0L, target, target)
                .castTo(indexType).reshape(1, 5);
        Runnable restoreEnvironment = lane.applyEnvironment();
        LaneUnderTest.LanePin pin = null;
        DspDiagnostics.clear();
        try (DspDiagnostics.Scope diagnostics = DspDiagnostics.scope(
                DspDiagnostics.COMPILE | DspDiagnostics.BACKEND | DspDiagnostics.GRAPH_REPLAY);
             SameDiff sd = SameDiff.create()) {
            SDVariable textInput = sd.placeHolder("text", dtype, 1, 5, 3);
            SDVariable visionInput = sd.placeHolder("vision", visionType, 1, 2, 3);
            SDVariable idsInput = sd.placeHolder("ids", indexType, 1, 5);
            DynamicCustomOp merge = new DynamicCustomOp("vision_embedding_merge", sd,
                    new SDVariable[] {textInput, visionInput, idsInput}, false) {
                @Override
                public List<DataType> calculateOutputDataTypes(List<DataType> inputTypes) {
                    return Collections.singletonList(dtype);
                }
            };
            merge.addIArgument(target);
            SDVariable output = merge.outputVariables()[0];
            sd.setGraphExecutionMode(lane.mode);
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);
            Map<String, INDArray> feeds = new LinkedHashMap<>();
            feeds.put("text", text);
            feeds.put("vision", vision);
            feeds.put("ids", ids);
            pin = lane.pinBeforeFirstCompile(sd, context);
            for (int step = 0; step < 12; ++step) {
                text.addi(1);
                vision.muli(-1);
                long[] tokenOrder = step % 2 == 0
                        ? new long[] {target - 1, target, 0L, target, target}
                        : new long[] {target, target - 1, target, target, 0L};
                ids.assign(Nd4j.createFromArray(tokenOrder).reshape(1, 5));
                INDArray expected = Nd4j.exec(DynamicCustomOp.builder("vision_embedding_merge")
                        .addInputs(text, vision, ids).addIntegerArguments(target).build())[0];
                INDArray actual = underPin(pin, "vision_embedding_merge", context,
                        () -> sd.output(feeds, output.name()).get(output.name()));
                if (step == 0)
                    selectLane(lane, sd, context);
                assertEquals(expected.dataType(), actual.dataType(), context);
                assertArrayEquals(expected.data().asBytes(), actual.data().asBytes(),
                        context + " stored bits at step " + step);
            }
            lane.assertEmittedInLane(sd.dsp(), "vision_embedding_merge", DspDiagnostics.getJsonReport(), context);
        } finally {
            if (pin != null) pin.close();
            restoreEnvironment.run();
        }
    }

    @ParameterizedTest(name = "{0}/{1}")
    @MethodSource("mutableCacheCases")
    void cacheUpdateWritesBothDistinctOutputs(LaneUnderTest lane, DataType dtype) {
        String context = lane + "/kv_cache_update/" + dtype;
        assumeTaken(lane, "kv_cache_update", dtype, context);
        INDArray key = Nd4j.zeros(dtype, 1, 5, 2, 3);
        INDArray value = Nd4j.valueArrayOf(new long[] {1, 5, 2, 3}, -7, dtype);
        INDArray newKey = Nd4j.linspace(1, 12, 12, DataType.DOUBLE).castTo(dtype).reshape(1, 2, 2, 3);
        INDArray newValue = newKey.neg();
        INDArray[] expected = Nd4j.exec(DynamicCustomOp.builder("kv_cache_update")
                .addInputs(key, value, newKey, newValue).addIntegerArguments(2).build());
        Runnable restoreEnvironment = lane.applyEnvironment();
        LaneUnderTest.LanePin pin = null;
        DspDiagnostics.clear();
        try (DspDiagnostics.Scope diagnostics = DspDiagnostics.scope(
                DspDiagnostics.COMPILE | DspDiagnostics.BACKEND | DspDiagnostics.GRAPH_REPLAY);
             SameDiff sd = SameDiff.create()) {
            SDVariable[] inputs = {
                    sd.placeHolder("key", dtype, 1, 5, 2, 3), sd.placeHolder("value", dtype, 1, 5, 2, 3),
                    sd.placeHolder("newKey", dtype, 1, 2, 2, 3), sd.placeHolder("newValue", dtype, 1, 2, 2, 3)};
            DynamicCustomOp update = new DynamicCustomOp("kv_cache_update", sd, inputs, false) {
                @Override
                public List<DataType> calculateOutputDataTypes(List<DataType> inputTypes) {
                    return Arrays.asList(dtype, dtype);
                }
            };
            update.addIArgument(2);
            SDVariable[] outputs = update.outputVariables();
            String[] names = {outputs[0].name(), outputs[1].name()};
            sd.setGraphExecutionMode(lane.mode);
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);
            Map<String, INDArray> feeds = new LinkedHashMap<>();
            feeds.put("key", key);
            feeds.put("value", value);
            feeds.put("newKey", newKey);
            feeds.put("newValue", newValue);
            pin = lane.pinBeforeFirstCompile(sd, context);
            for (int step = 0; step < 12; ++step) {
                Map<String, INDArray> actual = underPin(pin, "kv_cache_update", context, () -> sd.output(feeds, names));
                if (step == 0)
                    selectLane(lane, sd, context);
                for (int output = 0; output < names.length; ++output)
                    KernelCatalogComparison.assertBitExact(context + " output " + output + " at step " + step, expected[output], actual.get(names[output]));
            }
            lane.assertEmittedInLane(sd.dsp(), "kv_cache_update", DspDiagnostics.getJsonReport(), context);
        } finally {
            if (pin != null) pin.close();
            restoreEnvironment.run();
        }
    }

    @ParameterizedTest(name = "{0}/{1}")
    @MethodSource("mutableCacheCases")
    void activeSamplingPenaltiesMatchNative(LaneUnderTest lane, DataType dtype) {
        String context = lane + "/sampling_penalties/" + dtype;
        assumeTaken(lane, "sampling_penalties", dtype, context);
        INDArray logits = Nd4j.createFromArray(-2.0, -0.5, 0.0, 0.5, 2.0,
                1.0, -1.0, 0.25, 1.5, -0.25).castTo(dtype).reshape(2, 5);
        INDArray ids = Nd4j.createFromArray(0, 2, 2, 4, 0);
        double[] penalties = {1.3, 0.2, 0.5, 0.1};
        INDArray expected = Nd4j.exec(DynamicCustomOp.builder("sampling_penalties")
                .addInputs(logits, ids).addFloatingPointArguments(Doubles.asList(penalties)).build())[0];
        Runnable restoreEnvironment = lane.applyEnvironment();
        LaneUnderTest.LanePin pin = null;
        DspDiagnostics.clear();
        try (DspDiagnostics.Scope diagnostics = DspDiagnostics.scope(
                DspDiagnostics.COMPILE | DspDiagnostics.BACKEND | DspDiagnostics.GRAPH_REPLAY);
             SameDiff sd = SameDiff.create()) {
            SDVariable logitsInput = sd.placeHolder("logits", dtype, 2, 5);
            SDVariable idsInput = sd.placeHolder("history", DataType.INT, 5);
            DynamicCustomOp filter = new DynamicCustomOp("sampling_penalties", sd,
                    new SDVariable[] {logitsInput, idsInput}, false) {
                @Override
                public List<DataType> calculateOutputDataTypes(List<DataType> inputTypes) {
                    return Collections.singletonList(dtype);
                }
            };
            filter.addTArgument(penalties);
            SDVariable output = filter.outputVariables()[0];
            sd.setGraphExecutionMode(lane.mode);
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);
            Map<String, INDArray> feeds = new LinkedHashMap<>();
            feeds.put("logits", logits);
            feeds.put("history", ids);
            pin = lane.pinBeforeFirstCompile(sd, context);
            // Native penalties and min-p comparisons use FLOAT32; the row max retains its accumulator type.
            for (int step = 0; step < 12; ++step) {
                INDArray actual = underPin(pin, "sampling_penalties", context,
                        () -> sd.output(feeds, output.name()).get(output.name()));
                if (step == 0)
                    selectLane(lane, sd, context);
                assertEquals(expected.dataType(), actual.dataType(), context);
                KernelCatalogComparison.assertBitExact(context + " at step " + step, expected, actual);
            }
            lane.assertEmittedInLane(sd.dsp(), "sampling_penalties", DspDiagnostics.getJsonReport(), context);
        } finally {
            if (pin != null) pin.close();
            restoreEnvironment.run();
        }
    }

    static Stream<LaneUnderTest> alibiPrecisionCases() {
        return Stream.concat(LOWERING_LANES.stream(), Stream.of(LaneUnderTest.MLX))
                .filter(LaneUnderTest::available);
    }

    @ParameterizedTest(name = "{0}")
    @MethodSource("alibiPrecisionCases")
    void alibiPreservesDoubleScorePrecision(LaneUnderTest lane) {
        String context = lane + "/apply_alibi/DOUBLE";
        assumeTaken(lane, "apply_alibi", DataType.DOUBLE, context);
        double[] values = new double[12];
        for (int i = 0; i < values.length; ++i) values[i] = 1.0 + Math.scalb(i + 1.0, -40);
        INDArray scores = Nd4j.createFromArray(values).reshape(1, 2, 2, 3);
        INDArray expected = Nd4j.exec(DynamicCustomOp.builder("apply_alibi")
                .addInputs(scores).addIntegerArguments(2).build())[0];
        Runnable restoreEnvironment = lane.applyEnvironment();
        LaneUnderTest.LanePin pin = null;
        DspDiagnostics.clear();
        try (DspDiagnostics.Scope diagnostics = DspDiagnostics.scope(
                DspDiagnostics.COMPILE | DspDiagnostics.BACKEND | DspDiagnostics.GRAPH_REPLAY);
             SameDiff sd = SameDiff.create()) {
            SDVariable input = sd.placeHolder("scores", DataType.DOUBLE, 1, 2, 2, 3);
            DynamicCustomOp alibi = new DynamicCustomOp("apply_alibi", sd, new SDVariable[] {input}, false) {
                @Override
                public List<DataType> calculateOutputDataTypes(List<DataType> inputTypes) {
                    return Collections.singletonList(DataType.DOUBLE);
                }
            };
            alibi.addIArgument(2);
            SDVariable output = alibi.outputVariables()[0];
            sd.setGraphExecutionMode(lane.mode);
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);
            Map<String, INDArray> feeds = Collections.singletonMap("scores", scores);
            pin = lane.pinBeforeFirstCompile(sd, context);
            for (int step = 0; step < 12; ++step) {
                INDArray actual = underPin(pin, "apply_alibi", context,
                        () -> sd.output(feeds, output.name()).get(output.name()));
                if (step == 0) selectLane(lane, sd, context);
                KernelCatalogComparison.assertBitExact(context + " at step " + step, expected, actual);
            }
            lane.assertEmittedInLane(sd.dsp(), "apply_alibi", DspDiagnostics.getJsonReport(), context);
        } finally {
            if (pin != null) pin.close();
            restoreEnvironment.run();
        }
    }
}
