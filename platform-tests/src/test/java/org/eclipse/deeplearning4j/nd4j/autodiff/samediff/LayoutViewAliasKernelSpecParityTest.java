/* SPDX-License-Identifier: Apache-2.0 */
package org.eclipse.deeplearning4j.nd4j.autodiff.samediff;

import com.google.gson.JsonElement;
import com.google.gson.JsonObject;
import com.google.gson.JsonParser;
import java.nio.ByteBuffer;
import java.util.Arrays;
import java.util.Collections;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.regex.Pattern;
import java.util.stream.Stream;
import org.bytedeco.javacpp.Pointer;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.diagnostics.DspDiagnostics;
import org.nd4j.autodiff.samediff.execution.BackendPlanManager;
import org.nd4j.autodiff.samediff.execution.DspHandle;
import org.nd4j.autodiff.samediff.execution.DspPlanAssertions;
import org.nd4j.autodiff.samediff.internal.InferenceSession;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.api.ops.DynamicCustomOp.DynamicCustomOpsBuilder;
import org.nd4j.linalg.factory.Environment;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.indexing.NDArrayIndex;
import org.nd4j.nativeblas.NativeOps;
import org.nd4j.nativeblas.OpaqueNDArray;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Acceptance gate for shared storage semantics, not a neighboring arithmetic kernel.
 * Raw copies intentionally read buffer-start bytes even when the input is a view.
 * View-only tests inspect live, plan-owned aliases without requesting a copy of a
 * slot, moving its device storage, forcing an execution mode or clearing a plan.
 * Source-only wave2 fixture: CPU/Triton RAW_BUFFER binding and reshapeas descriptor
 * publication remain explicit integration obligations until these hard gates pass.
 */
@Tag("dsp")
class LayoutViewAliasKernelSpecParityTest {
    private static final DataType[] TYPES = {DataType.HALF, DataType.BFLOAT16, DataType.FLOAT, DataType.DOUBLE};
    private static final String[] LAYOUTS = {"c", "f", "offset", "step", "negative", "permuted"};

    static Stream<Arguments> storageCases() {
        Stream<Arguments> masks = Arrays.stream(TYPES).flatMap(dtype -> Arrays.stream(LAYOUTS).flatMap(layout ->
                Stream.of("triu_bp", "triu_bp_scalar", "triu_bp_vector", "triu_bp_scalar_output")
                        .map(op -> Arguments.of(dtype, layout, op))));
        Stream<Arguments> bytes = Stream.of(DataType.BOOL, DataType.BYTE, DataType.UBYTE, DataType.SHORT,
                DataType.UINT16, DataType.INT, DataType.UINT32, DataType.LONG, DataType.UINT64,
                DataType.HALF, DataType.BFLOAT16, DataType.FLOAT, DataType.DOUBLE)
                .flatMap(dtype -> Arrays.stream(LAYOUTS).flatMap(layout ->
                        (dtype.width() < 8 ? Stream.of("linear_copy", "bitcast", "bitcast_bytes", "bitcast_widen")
                                : Stream.of("linear_copy", "bitcast", "bitcast_bytes"))
                                .map(op -> Arguments.of(dtype, layout, op))));
        Stream<Arguments> materializedReshapes = Arrays.stream(TYPES).flatMap(dtype ->
                Stream.of("reshape_no_copy_c", "reshape_no_copy_f").map(op -> Arguments.of(dtype, "permuted", op)));
        return Stream.concat(Stream.concat(masks, bytes), materializedReshapes);
    }

    static Stream<Arguments> aliasCases() {
        return Arrays.stream(TYPES).flatMap(dtype -> Stream.of('c', 'f').map(order -> Arguments.of(dtype, order)));
    }

    private static INDArray payload(DataType dtype, int length) {
        double[] values = new double[length];
        double[] pattern = {-0.0, 0.0, Double.longBitsToDouble(0x7ff8000000000123L),
                Double.POSITIVE_INFINITY, Double.NEGATIVE_INFINITY, Double.MIN_VALUE,
                -Double.MIN_VALUE, 1.0000000000000002, -3.25, 0.333251953125};
        for (int i = 0; i < length; ++i) values[i] = pattern[i % pattern.length];
        try (INDArray source = Nd4j.createFromArray(values)) {
            INDArray cast = source.castTo(dtype);
            try { return cast.dup('c'); }
            finally { if (cast != source) cast.close(); }
        }
    }

    private static INDArray view(INDArray backing, String layout) {
        return view(backing, layout, new long[]{4, 6});
    }

    private static INDArray view(INDArray backing, String layout, long[] shape) {
        long rows = shape[0], cols = shape[1];
        switch (layout) {
            case "c": return Nd4j.create(backing.data(), shape, new long[]{cols, 1}, 0, 'c');
            case "f": return Nd4j.create(backing.data(), shape, new long[]{1, rows}, 0, 'f');
            case "offset": return Nd4j.create(backing.data(), shape, new long[]{cols, 1}, 5, 'c');
            case "step": return Nd4j.create(backing.data(), shape, new long[]{cols * 2, 2}, 5, 'c');
            case "negative": return Nd4j.create(backing.data(), shape, new long[]{-cols * 2, -2}, 51, 'c');
            case "permuted": return Nd4j.create(backing.data(), shape, new long[]{1, rows + 3}, 3, 'f');
            default: throw new IllegalArgumentException(layout);
        }
    }

    private static INDArray storageInput(INDArray backing, String layout, String kind) {
        if (kind.equals("bitcast_widen")) {
            long ratio = 8 / backing.dataType().width();
            return view(backing, layout, new long[]{24 / ratio, ratio});
        }
        if (kind.equals("triu_bp_scalar_output")) return Nd4j.scalar(backing.dataType(), 1.0);
        if (kind.equals("triu_bp_vector")) {
            long stride = layout.equals("negative") ? -2 : layout.equals("step") || layout.equals("permuted") ? 2 : 1;
            long offset = stride < 0 ? 51 : layout.equals("offset") || stride > 1 ? 5 : 0;
            return Nd4j.create(backing.data(), new long[]{24}, new long[]{stride}, offset, 'c');
        }
        return view(backing, layout);
    }

    private static SDVariable custom(SameDiff sd, String opName, DataType outputType, SDVariable[] inputs,
                                     long... arguments) {
        DynamicCustomOp op = new DynamicCustomOp(opName, sd, inputs) {
            @Override
            public List<DataType> calculateOutputDataTypes(List<DataType> inputTypes) {
                return Collections.singletonList(outputType);
            }
        };
        op.addIArgument(arguments);
        return op.outputVariable();
    }

    private static DataType bitType(DataType dtype) {
        if (dtype.width() == 8) return DataType.LONG;
        if (dtype.width() == 4) return DataType.INT;
        return dtype.width() == 2 ? DataType.SHORT : DataType.BYTE;
    }

    private static void assertBits(INDArray expected, INDArray actual, String context) {
        assertEquals(expected.dataType(), actual.dataType(), context + ": dtype");
        assertArrayEquals(expected.shape(), actual.shape(), context + ": shape");
        try (INDArray e = expected.dup('c'); INDArray a = actual.dup('c')) {
            ByteBuffer eb = e.data().asNio(), ab = a.data().asNio();
            int bytes = Math.toIntExact(e.length() * e.dataType().width());
            for (int i = 0; i < bytes; ++i) assertEquals(eb.get(i), ab.get(i), context + ": byte " + i);
        }
    }

    private static String backend() {
        String artifact = Nd4j.getBackend().getClass().getSimpleName().toLowerCase(Locale.ROOT);
        return artifact.contains("vulkan") ? "Vulkan" : artifact.contains("jcublas") ? "Triton GPU" : "MLIR CPU JIT";
    }

    private static void selectLaneOnce(DspHandle handle) {
        String lane = backend();
        if (lane.equals("Vulkan")) return; // the Vulkan artifact's only catalog lane; the plan resolves it unpinned
        handle.setBackendPriority(lane);
        assertTrue(handle.availableBackends().contains(lane), "required layout lane unavailable: " + handle.availableBackends());
        for (int i = 0; i < handle.numSegments(); ++i) {
            BackendPlanManager.setSegmentBackendOverride(handle.getNativePlanHandle(), i, lane);
            handle.invalidateSegmentCache(i); // initial compiler selection ONLY, never after a control change
        }
    }

    private static void assertKernelOwner(SameDiff sd, String opName) {
        DspHandle handle = sd.dsp();
        assertEquals(1, handle.totalSlots(), "single-op graph must not borrow a neighboring compiled slot");
        assertEquals(opName, handle.slotOpName(0));
        if (backend().equals("Vulkan")) {
            DspPlanAssertions.assertAllSegmentsCompiledWith(sd, "Vulkan", opName);
            DspPlanAssertions.assertNoSlotBySlotFallback(sd, opName);
            String diagnostics = Nd4j.getNativeOps().dspDiagGetJsonReport();
            assertTrue(Pattern.compile("vulkan_backend REPLAY_DONE[^\\r\\n}]*dispatches=1(?:[^0-9]|$)")
                    .matcher(diagnostics).find(), "the subject must own exactly one Vulkan compute dispatch: " + diagnostics);
            return;
        }
        int owned = 0;
        for (int s = 0; s < handle.numSegments(); ++s) {
            String text = handle.segmentCompilationAudit(s);
            JsonObject audit = new JsonParser().parse(text).getAsJsonObject();
            assertEquals(backend(), audit.get("compiledByBackend").getAsString(), text);
            assertFalse(audit.get("compilationFailed").getAsBoolean(), text);
            for (JsonElement item : audit.getAsJsonArray("operations")) {
                JsonObject op = item.getAsJsonObject();
                assertEquals(opName, op.get("opName").getAsString(), text);
                assertTrue(op.get("wasCompiled").getAsBoolean(), text);
                assertFalse(op.get("isNativeHandled").getAsBoolean(), text);
                ++owned;
            }
        }
        assertEquals(1, owned, "the actual layout/mask slot needs one EMITTED owner");
    }

    // putScalar on a BOOL-typed array rejects any value outside {0.0, 1.0} (see
    // BaseNDArray's Preconditions guard), so the diverse non-BOOL mutation values below
    // (7.25, -3.25, 2.5) would throw for the BOOL dtype parameterization. Canonicalize to
    // 0.0/1.0 only for BOOL, preserving the original value (and its step-to-step diversity)
    // for every other dtype.
    private static double boolSafe(DataType dtype, double value) {
        return dtype == DataType.BOOL ? (value != 0.0 ? 1.0 : 0.0) : value;
    }

    @ParameterizedTest(name = "dtype={0} layout={1} op={2}")
    @MethodSource("storageCases")
    void storageProgramsAndFirstChangedControl(DataType dtype, String layout, String kind) {
        Environment env = Nd4j.getEnvironment();
        boolean oldDsp = InferenceSession.isDynamicShapePlanEnabled();
        InferenceSession.setDynamicShapePlanEnabled(true);
        boolean oldHelpers = env.helpersAllowed(), oldAll = env.tritonCompileAll(), oldAlways = env.tritonAlwaysCompile();
        String oldIncludes = env.tritonIncludeTypes();
        env.allowHelpers(false);
        env.setTritonCompileAll(true);
        env.setTritonAlwaysCompile(true);
        env.setTritonIncludeTypes("SHAPE_MANIPULATION,ELEMENTWISE");
        DspDiagnostics.clear();
        try (DspDiagnostics.Scope replayEvents = DspDiagnostics.scope(DspDiagnostics.GRAPH_REPLAY);
             INDArray backing = payload(dtype, 80); INDArray x = storageInput(backing, layout, kind);
             INDArray gradientBacking = payload(dtype, 80);
             INDArray gradientView = kind.equals("triu_bp_vector") ? storageInput(gradientBacking, layout, kind) : view(gradientBacking, layout);
             INDArray scalarGradient = Nd4j.scalar(dtype, -0.0);
             INDArray target = Nd4j.createFromArray(2L, 12L); SameDiff sd = SameDiff.create()) {
            String opName = kind.startsWith("triu_bp") ? "triu_bp" : kind.startsWith("bitcast") ? "bitcast"
                    : kind.startsWith("reshape_no_copy") ? "reshape_no_copy" : kind;
            long orderMarker = kind.endsWith("_f") ? -102 : -99;
            long diagonal = kind.equals("triu_bp_vector") ? 2 : -1;
            DataType outputType = kind.equals("bitcast_bytes") ? DataType.BYTE : kind.equals("bitcast_widen") ? DataType.LONG
                    : kind.equals("bitcast") ? bitType(dtype) : dtype;
            SDVariable input = sd.placeHolder("x", dtype, x.shape());
            SDVariable output;
            boolean scalar = kind.equals("triu_bp_scalar");
            INDArray grad = scalar ? scalarGradient : gradientView;
            if (opName.equals("triu_bp")) {
                SDVariable g = sd.placeHolder("g", dtype, grad.shape());
                output = custom(sd, opName, dtype, new SDVariable[]{input, g}, diagonal);
            } else if (opName.equals("linear_copy") || opName.equals("reshape_no_copy")) {
                SDVariable shape = sd.placeHolder("shape", DataType.LONG, 2);
                output = opName.equals("reshape_no_copy")
                        ? custom(sd, opName, dtype, new SDVariable[]{input, shape}, orderMarker)
                        : custom(sd, opName, dtype, new SDVariable[]{input, shape});
            } else output = custom(sd, opName, outputType, new SDVariable[]{input}, outputType.toInt());
            sd.updateVariableNameAndReference(output, "out");
            sd.setOutputs("out");
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);
            Map<String, INDArray> feeds = opName.equals("triu_bp") ? Map.of("x", x, "g", grad)
                    : opName.equals("linear_copy") || opName.equals("reshape_no_copy")
                        ? Map.of("x", x, "shape", target) : Map.of("x", x);
            for (int step = 0; step < 10; ++step) {
                if (step == 4) { target.putScalar(0, 3); target.putScalar(1, 8); }
                scalarGradient.putScalar(0, boolSafe(dtype, step % 2 == 0 ? -0.0 : 7.25));
                backing.putScalar(0, boolSafe(dtype, step % 2 == 0 ? -0.0 : -3.25));
                gradientBacking.putScalar(5, boolSafe(dtype, step % 2 == 0 ? -0.0 : 2.5));
                DynamicCustomOpsBuilder nativeOp = DynamicCustomOp.builder(opName).addInputs(x);
                if (opName.equals("triu_bp")) nativeOp.addInputs(grad).addIntegerArguments(diagonal);
                else if (opName.equals("linear_copy")) nativeOp.addInputs(target);
                else if (opName.equals("reshape_no_copy")) nativeOp.addInputs(target).addIntegerArguments(orderMarker);
                else nativeOp.addIntegerArguments(outputType.toInt());
                try (INDArray untouched = backing.dup('c'); INDArray expected = Nd4j.exec(nativeOp.build())[0]) {
                    INDArray actual = sd.output(feeds, "out").get("out");
                    assertBits(expected, actual, kind + "/" + dtype + "/" + layout + "/FIRST step=" + step);
                    assertBits(untouched, backing, "input backing and sentinels must not be written");
                    if (step == 0) selectLaneOnce(sd.dsp());
                    else if (step >= 3) assertKernelOwner(sd, opName);
                }
            }
        } finally {
            env.allowHelpers(oldHelpers);
            env.setTritonCompileAll(oldAll);
            env.setTritonAlwaysCompile(oldAlways);
            env.setTritonIncludeTypes(oldIncludes);
            InferenceSession.setDynamicShapePlanEnabled(oldDsp);
        }
    }

    @ParameterizedTest(name = "caller output dtype={0} order={1}")
    @MethodSource("aliasCases")
    void callerOutputViewsPreserveOffsetsAndSentinels(DataType dtype, char order) {
        try (INDArray inputBacking = payload(dtype, 80); INDArray input = view(inputBacking, "permuted");
             INDArray outputBacking = Nd4j.valueArrayOf(new long[]{96}, -17.0, dtype);
             INDArray expectedBacking = outputBacking.dup('c');
             INDArray output = Nd4j.create(outputBacking.data(), new long[]{2, 12}, new long[]{-26, -2}, 63, 'c');
             INDArray expectedView = Nd4j.create(expectedBacking.data(), new long[]{2, 12}, new long[]{-26, -2}, 63, 'c')) {
            INDArray expected = Nd4j.exec(DynamicCustomOp.builder("reshape_no_copy").addInputs(input)
                    .addIntegerArguments(2, 12, -(long) order).build())[0];
            try {
                expectedView.assign(expected);
                Nd4j.exec(DynamicCustomOp.builder("reshape_no_copy").addInputs(input).addOutputs(output)
                        .addIntegerArguments(2, 12, -(long) order).build());
                assertBits(expected, output, "caller output logical order " + order);
                assertBits(expectedBacking, outputBacking, "caller output untouched sentinel bytes");
            } finally { expected.close(); }
        }
        try (INDArray inputBacking = payload(dtype, 80); INDArray input = view(inputBacking, "negative");
             INDArray shape = Nd4j.createFromArray(2L, 12L);
             INDArray outputBacking = Nd4j.valueArrayOf(new long[]{96}, -17.0, dtype);
             INDArray expectedBacking = outputBacking.dup('c');
             INDArray prefix = expectedBacking.get(NDArrayIndex.interval(0, 80));
             INDArray output = Nd4j.create(outputBacking.data(), new long[]{2, 12}, new long[]{-26, -2}, 63, 'c')) {
            prefix.assign(inputBacking); // independent buffer-start byte oracle, not input's logical view
            Nd4j.exec(DynamicCustomOp.builder("linear_copy").addInputs(input, shape).addOutputs(output).build());
            assertBits(expectedBacking, outputBacking, "raw copy must preserve the uncopied destination tail");
        }
        // Native reshape_no_copy does not write when an already-published output
        // shares the input DataBuffer, even when their addressed views are disjoint.
        try (INDArray backing = payload(dtype, 160); INDArray before = backing.dup('c');
             INDArray input = Nd4j.create(backing.data(), new long[]{4, 6}, new long[]{6, 1}, 5, 'c');
             INDArray output = Nd4j.create(backing.data(), new long[]{2, 12}, new long[]{24, 2}, 79, 'c')) {
            Nd4j.exec(DynamicCustomOp.builder("reshape_no_copy").addInputs(input).addOutputs(output)
                    .addIntegerArguments(2, 12, -(long) order).build());
            assertBits(before, backing, "same-buffer disjoint native view must remain zero-copy");
        }
    }

    static Stream<Arguments> nativeTriangleCases() {
        return Arrays.stream(TYPES).flatMap(outputType -> Arrays.stream(TYPES).flatMap(gradientType ->
                Stream.of(0, 1, 2, 3).flatMap(rank -> Stream.of(false, true)
                        .map(scalarGradient -> Arguments.of(outputType, gradientType, rank, scalarGradient)))));
    }

    private static long[] triangleShape(int rank) {
        return rank == 0 ? new long[0] : rank == 1 ? new long[]{6}
                : rank == 2 ? new long[]{2, 3} : new long[]{2, 2, 3};
    }

    private static INDArray triangleView(INDArray backing, int rank, String layout) {
        if (rank == 0) return Nd4j.create(backing.data(), new long[0], new long[0], 5, 'c');
        if (rank == 1) {
            long stride = layout.equals("negative") ? -2 : layout.equals("step") || layout.equals("permuted") ? 2 : 1;
            long offset = stride < 0 ? 51 : layout.equals("offset") || stride > 1 ? 5 : 0;
            return Nd4j.create(backing.data(), triangleShape(rank), new long[]{stride}, offset, 'c');
        }
        if (rank == 2) return view(backing, layout, triangleShape(rank));
        switch (layout) {
            case "c": return Nd4j.create(backing.data(), triangleShape(rank), new long[]{6, 3, 1}, 0, 'c');
            case "f": return Nd4j.create(backing.data(), triangleShape(rank), new long[]{1, 2, 4}, 0, 'f');
            case "offset": return Nd4j.create(backing.data(), triangleShape(rank), new long[]{6, 3, 1}, 5, 'c');
            case "step": return Nd4j.create(backing.data(), triangleShape(rank), new long[]{16, 8, 2}, 5, 'c');
            case "negative": return Nd4j.create(backing.data(), triangleShape(rank), new long[]{-16, -8, -2}, 51, 'c');
            case "permuted": return Nd4j.create(backing.data(), triangleShape(rank), new long[]{3, 1, 8}, 3, 'f');
            default: throw new IllegalArgumentException(layout);
        }
    }

    @ParameterizedTest(name = "native triu_bp out={0} grad={1} rank={2} scalarGrad={3}")
    @MethodSource("nativeTriangleCases")
    void nativeTriangularMaskUsesOutputStorageAndVectorRowZero(DataType outputType, DataType gradientType,
                                                              int rank, boolean scalarGradient) {
        long[] shape = triangleShape(rank);
        int length = rank == 0 ? 1 : rank == 3 ? 12 : 6;
        for (String layout : rank == 0 ? new String[]{"c"} : LAYOUTS) {
            try (INDArray input = Nd4j.valueArrayOf(shape, -99.0, outputType);
                 INDArray gradientBacking = Nd4j.valueArrayOf(new long[]{80}, -31.0, gradientType);
                 INDArray gradient = scalarGradient ? Nd4j.scalar(gradientType, 2.5)
                         : triangleView(gradientBacking, rank, layout);
                 INDArray outputBacking = Nd4j.valueArrayOf(new long[]{96}, -17.0, outputType);
                 INDArray expectedBacking = outputBacking.dup('c');
                 INDArray output = triangleView(outputBacking, rank, layout.equals("negative") ? "permuted" : "negative");
                 INDArray expectedView = triangleView(expectedBacking, rank, layout.equals("negative") ? "permuted" : "negative")) {
                for (int diagonal : new int[]{-1, 0, 2}) {
                    for (int step = 0; step < 2; ++step) {
                        double[] values = new double[length], masked = new double[length];
                        double scalarValue = step + 2.5;
                        for (int i = 0; i < length; ++i) {
                            values[i] = step + (i + 1) * 0.25;
                            int row = rank >= 2 ? (i / 3) % 2 : 0;
                            int col = rank == 1 ? i : i % 3;
                            masked[i] = rank == 0 || row + diagonal > col ? 0.0
                                    : scalarGradient ? scalarValue : values[i];
                        }
                        String context = "native triu_bp " + outputType + "/" + gradientType + " rank=" + rank
                                + " layout=" + layout + " diag=" + diagonal + " scalar=" + scalarGradient + " step=" + step;
                        try (INDArray source = Nd4j.create(values, shape, 'c');
                             INDArray expectedDouble = Nd4j.create(masked, shape, 'c');
                             INDArray expected = Nd4j.create(outputType, shape)) {
                            if (scalarGradient) gradient.assign(scalarValue);
                            else gradient.assign(source);
                            expected.assign(expectedDouble);
                            outputBacking.assign(-17.0);
                            expectedBacking.assign(-17.0);
                            expectedView.assign(expected);
                            try (INDArray gradientBefore = gradient.dup('c')) {
                                Nd4j.exec(DynamicCustomOp.builder("triu_bp").addInputs(input, gradient)
                                        .addOutputs(output).addIntegerArguments(diagonal).build());
                                assertBits(expected, output, context);
                                assertBits(expectedBacking, outputBacking, context + ": backing sentinels");
                                assertBits(gradientBefore, gradient, context + ": gradO unchanged");
                            }
                        }
                    }
                }
            }
        }
    }

    static Stream<Arguments> emptyStorageCases() {
        return Arrays.stream(TYPES).flatMap(dtype -> Stream.of("linear_copy", "linear_copy_alias", "bitcast", "triu_bp")
                .flatMap(op -> Stream.of(80, 112).map(sourceLength -> Arguments.of(dtype, op, sourceLength))));
    }

    @ParameterizedTest(name = "empty storage dtype={0} op={1} sourceLength={2}")
    @MethodSource("emptyStorageCases")
    void emptyLogicalOutputsRespectFullBufferAction(DataType dtype, String opName, int sourceLength) {
        try (INDArray inputBacking = payload(dtype, sourceLength);
             INDArray outputBacking = Nd4j.valueArrayOf(new long[]{96}, -17.0, dtype);
             INDArray target = Nd4j.createFromArray(0L);
             INDArray scalarGradient = Nd4j.scalar(dtype, 2.5)) {
            boolean rawCopy = opName.startsWith("linear_copy");
            INDArray destination = opName.equals("linear_copy_alias") ? inputBacking : outputBacking;
            try (INDArray input = rawCopy ? view(inputBacking, "negative")
                         : Nd4j.create(inputBacking.data(), new long[]{0}, new long[]{2}, 5, 'c', dtype);
                 INDArray output = Nd4j.create(destination.data(), new long[]{0}, new long[]{-2}, 7, 'c', dtype);
                 INDArray expectedBacking = destination.dup('c');
                 INDArray inputBefore = inputBacking.dup('c')) {
                assertTrue(output.isEmpty(), "fixture must have an empty logical output");
                assertEquals(destination.data().length(), output.data().length(), "empty view must retain full backing storage");
                assertEquals(sourceLength, input.data().length(), "source view must retain full backing storage");
                assertEquals(!rawCopy, input.isEmpty(), "source logical emptiness is part of the native contract");
                assertTrue(destination.data().length() > 0, "fixture must retain nonempty backing storage");
                if (opName.equals("linear_copy")) {
                    long count = Math.min(sourceLength, destination.length());
                    try (INDArray sourcePrefix = inputBacking.get(NDArrayIndex.interval(0, count));
                         INDArray expectedPrefix = expectedBacking.get(NDArrayIndex.interval(0, count))) {
                        expectedPrefix.assign(sourcePrefix);
                    }
                }
                DynamicCustomOpsBuilder op = DynamicCustomOp.builder(rawCopy ? "linear_copy" : opName)
                        .addInputs(input).addOutputs(output);
                if (rawCopy) op.addInputs(target);
                else if (opName.equals("bitcast")) op.addIntegerArguments(dtype.toInt());
                else op.addInputs(scalarGradient).addIntegerArguments(2);
                Nd4j.exec(op.build());
                assertEquals(0L, output.length());
                assertBits(expectedBacking, destination, "empty view " + opName + ": full backing and uncopied tail");
                assertBits(inputBefore, inputBacking, "empty view " + opName + ": source unchanged");
            }
        }
    }

    private static long liveAddress(NativeOps ops, OpaqueNDArray array) {
        assertNotNull(array, "alias audit requires a live plan-owned wrapper");
        assertFalse(array.isNull(), "alias audit wrapper was withheld");
        Pointer address = ops.getOpaqueNDArraySpecialBufferNoSync(array);
        if (address == null || address.isNull()) address = ops.getOpaqueNDArrayPrimaryBufferNoSync(array);
        assertNotNull(address);
        assertFalse(address.isNull());
        return address.address(); // compare while plan and both wrappers remain pinned; never retain it
    }

    @ParameterizedTest(name = "alias dtype={0} order={1}")
    @MethodSource("aliasCases")
    void viewOnlyPathUsesPublishedAliasWithoutMaterializing(DataType dtype, char order) {
        boolean oldDsp = InferenceSession.isDynamicShapePlanEnabled();
        InferenceSession.setDynamicShapePlanEnabled(true);
        try (INDArray backing = payload(dtype, 24); INDArray input = backing.reshape(4, 6); SameDiff sd = SameDiff.create()) {
            SDVariable owned = sd.placeHolder("x", dtype, 4, 6).mul("owned", 1.0);
            SDVariable source = order == 'f' ? sd.permute("source", owned, 1, 0) : owned;
            SDVariable alias = custom(sd, "reshape_no_copy", dtype, new SDVariable[]{source}, 2, 12, -(long) order);
            sd.updateVariableNameAndReference(alias, "out");
            sd.setOutputs("out");
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);
            NativeOps ops = Nd4j.getNativeOps();
            // "owned"/"source" are intermediate variables that are never requested as
            // plan outputs (only "out" is, via sd.setOutputs("out") and the output()
            // call below) -- and they must stay that way: requested outputs are part
            // of the shape-keyed plan cache key, and DSP applies special output
            // isolation/materialization handling to requested outputs, so making the
            // view a requested output would change the very plan whose
            // non-materialization this test is proving. Resolve the intermediate's
            // slot via slotIndexForVariable(), which scans every op's declared
            // output-variable names across the plan's whole slot table (not just the
            // requested-outputs set that slotIndexForOutput()/findOutputIndex() is
            // restricted to), so lookup works without touching requested outputs.
            String sourceName = order == 'f' ? "source" : "owned";
            for (int step = 0; step < 10; ++step) {
                input.putScalar(0, step % 2 == 0 ? -0.0 : 3.25);
                INDArray actual = sd.output(Map.of("x", input), "out").get("out");
                try (INDArray nativeOwned = input.mul(1.0)) {
                    INDArray nativeSource = order == 'f' ? nativeOwned.permute(1, 0) : nativeOwned;
                    try {
                        INDArray expected = Nd4j.exec(DynamicCustomOp.builder("reshape_no_copy").addInputs(nativeSource)
                                .addIntegerArguments(2, 12, -(long) order).build())[0];
                        try { assertBits(expected, actual, "view alias raw bytes step=" + step); }
                        finally { if (expected != nativeSource && expected != nativeOwned) expected.close(); }
                    } finally { if (nativeSource != nativeOwned) nativeSource.close(); }
                }
                assertArrayEquals(new long[]{2, 12}, actual.shape());
                DspHandle handle = sd.dsp();
                DspPlanCompilation.requireCompiled(handle, "view-only publication");
                int sourceSlot = handle.slotIndexForVariable(sourceName);
                int aliasSlot = handle.slotIndexForOp("reshape_no_copy");
                assertTrue(sourceSlot >= 0 && aliasSlot >= 0);
                assertEquals(liveAddress(ops, ops.getPlanSlotOutputArray(handle.getNativePlanHandle(), sourceSlot)),
                        liveAddress(ops, ops.getPlanSlotOutputArray(handle.getNativePlanHandle(), aliasSlot)),
                        "view-only reshape must share the source address, not a copied kernel result; step=" + step);
            }
        } finally {
            InferenceSession.setDynamicShapePlanEnabled(oldDsp);
        }
    }
}

