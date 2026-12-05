/*
 * SPDX-License-Identifier: Apache-2.0
 */
package org.eclipse.deeplearning4j.nd4j.autodiff.samediff;

import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.internal.InferenceSession;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Environment;
import org.nd4j.linalg.factory.Nd4j;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.EnumSet;
import java.util.LinkedHashMap;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.regex.Pattern;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * {@code causal_conv1d} and {@code causal_conv1d_with_prefix} on the carried-input convolution schedule
 * ({@code ConvolutionSchedule.h}'s {@code ConvolutionCarry}), each lane against plain native execution (DSP and
 * platform helpers off) while {@link SameDiff#setGraphExecutionMode} forces the lane under test.
 *
 * <p>The schedule is declared once, centrally, and every lane that maps its primitives admits it: the convolution's
 * leading window reads a carried history ({@code stateIn}, the {@code K - 1} inputs before this call) and the
 * updated history is written out, composed over TAKE / OFFSET / FILL / SELECT / BROADCAST / WIDEN / NARROW with the
 * tap sum a LOOP fold in native's association order (newest lag first, one rounding per product and per add). One
 * position stage is planned per written output: the activations, the retained history, and for
 * {@code causal_conv1d_with_prefix} the per-prefix snapshot, whose slots beyond {@code actualLen} are untouched
 * (native's snapshot output is not FULLY_WRITING, so the framework hands it over pre-zeroed). A lane that stores per
 * position leaves them as supplied with a masked per-lane store (WHEN, PER_LANE); a whole-space lane, which stores
 * each output whole, writes SELECT(covered, element, 0) -- the pre-zeroed value -- over the same snapshot element.
 *
 * <p>What is pinned here:
 * <ul>
 *   <li>{@link #carriedConvolutionMatchesNative}: every output of both rows bit for bit against native, for FLOAT /
 *       HALF / BFLOAT16 / DOUBLE operands, INT32 operands (legalized to the FLOAT compute type the op's auto-cast
 *       uses, never declined), activations narrower than the weights and the state, and integers beyond 2^24 against
 *       DOUBLE weights (the integer is rounded to the FLOAT compute type first and only then widened); at one decode
 *       step, a prefill, a prefill cut short by {@code actualLen}, an empty / over-long / negative
 *       {@code actualLen} (clamped), a window longer than the sequence, and a two-tap kernel; with and without bias,
 *       carried state and {@code actualLen}, SiLU and the identity, and both weight layouts. A lane that declines
 *       the row at a storage type runs the native op, which must then match too;</li>
 *   <li>{@link #rowIsACensusRowOnTheLane} and {@link #integerInputsAreLegalizedNotDeclined}: the census answers
 *       for the rows on every lane, a lowering lane that does not take a row names the primitive it lacks, and a
 *       lane that takes the row at FLOAT takes it at INT32;</li>
 *   <li>{@link #wholeSpaceLaneSelectsTheZeroBaseBeyondActualLen}: a whole-space lane takes the snapshot wherever it
 *       takes causal_conv1d (the snapshot asks no primitive the convolution does not) and writes exactly zero in
 *       every slot {@code actualLen} leaves untouched.</li>
 * </ul>
 *
 * <p>Prefix slots at {@code t >= min(actualLen, L)} are unspecified through SameDiff (the framework allocates the
 * output; native leaves them as supplied), so only the covered slots are compared, plus the output's shape and
 * dtype -- the same contract the gated_delta_rule prefix is held to.
 */
class CausalConvCarriedLaneParityTest {

    private static final String CAUSAL_ROW = "causal_conv1d";
    private static final String PREFIX_ROW = "causal_conv1d_with_prefix";

    private static final int BATCH = 2;
    private static final int CHANNELS = 5;

    /** The tensor tokens of the carried-input convolution program: ProgramPrimitives.cpp's CONVOLUTION entry (the
     *  base, WIDEN and the LOOP fold of CONVOLUTION_ACCUMULATES) plus the snapshot's masked store on a lane that
     *  stores per position. */
    private static final Pattern PROGRAM_TOKEN =
            Pattern.compile("\\b(OFFSET|TAKE|BROADCAST|FILL|NARROW|WIDEN|SELECT|LOOP|WHEN)\\b");

    /** The census dtypes a row is asked at. */
    private static final DataType[] CENSUS_DTYPES =
            {DataType.FLOAT, DataType.HALF, DataType.BFLOAT16, DataType.DOUBLE, DataType.INT32};

    /** The lanes that lower the program themselves; a vendor delegation lane (ACL, NNAPI, oneDNN Graph, OpenVINO)
     *  declines every row it has no helper for through its region pin and names no primitive. */
    private static final LaneUnderTest[] LOWERING_LANES = {
            LaneUnderTest.CPU_MLIR, LaneUnderTest.TRITON, LaneUnderTest.NVRTC, LaneUnderTest.PTX,
            LaneUnderTest.VULKAN, LaneUnderTest.MLX, LaneUnderTest.TPU};

    /** The whole-space lanes: each output is stored whole, so the snapshot's untouched slots are the zero base. */
    private static final LaneUnderTest[] WHOLE_SPACE_LANES = {LaneUnderTest.MLX, LaneUnderTest.TPU};

    // ------------------------------------------------------------------
    // the case axes
    // ------------------------------------------------------------------

    /** The two rows. */
    enum Form {
        CAUSAL(CAUSAL_ROW, 2),
        WITH_PREFIX(PREFIX_ROW, 3);

        final String row;
        final int outputs;

        Form(String row, int outputs) {
            this.row = row;
            this.outputs = outputs;
        }
    }

    /** The storage types of x (and the bias, which must match it), the weights and the carried state. */
    enum Types {
        FLOAT(DataType.FLOAT, DataType.FLOAT, DataType.FLOAT),
        HALF(DataType.HALF, DataType.HALF, DataType.HALF),
        BFLOAT16(DataType.BFLOAT16, DataType.BFLOAT16, DataType.BFLOAT16),
        DOUBLE(DataType.DOUBLE, DataType.DOUBLE, DataType.DOUBLE),
        /** Integer activations, bias, weights and state: each is cast to the FLOAT compute type by the op. */
        INT32(DataType.INT32, DataType.INT32, DataType.INT32),
        /** Activations narrower than the weights and the carried state: the accumulator and the state type follow
         *  the wider operands while the output stays the activation type. */
        HALF_FLOAT_STATE(DataType.HALF, DataType.FLOAT, DataType.FLOAT),
        /** Integers beyond 2^24 against DOUBLE weights and state: the integer is first rounded to the FLOAT
         *  compute type (as the op's auto-cast does) and only then widened to the DOUBLE accumulator. */
        INT32_DOUBLE_STATE(DataType.INT32, DataType.DOUBLE, DataType.DOUBLE);

        final DataType x;
        final DataType weight;
        final DataType state;

        Types(DataType x, DataType weight, DataType state) {
            this.x = x;
            this.weight = weight;
            this.state = state;
        }

        boolean mixed() {
            return x != weight || x != state;
        }

        boolean largeIntegers() {
            return this == INT32_DOUBLE_STATE;
        }

        Set<DataType> distinct() {
            return new LinkedHashSet<>(Arrays.asList(x, weight, state));
        }

        /** The activation output's dtype: the floating compute type of x. */
        DataType outputType() {
            return floating(x);
        }

        /** The retained history's (and the prefix snapshot's) dtype: the compute type of the carried state, or of x
         *  when no state is passed. */
        DataType stateType(boolean statePresent) {
            return floating(statePresent ? state : x);
        }
    }

    /** One call: the sequence length L, the actualLen operand, and the kernel width K. */
    enum Shape {
        /** One decode step: the window is the carried history plus one input. */
        DECODE(1, 1L, 4),
        /** One decode step of a two-tap kernel: a single carried element. */
        DECODE_K2(1, 1L, 2),
        /** A prefill longer than the window: after K - 1 steps the window is inputs alone. */
        PREFILL(7, 7L, 4),
        /** A prefill cut short: only the first actualLen steps are consumed, the carried history ends there. */
        PARTIAL(7, 4L, 4),
        /** A sequence shorter than the carried history: the retained history mixes old state and new inputs. */
        SHORT_PREFILL(2, 2L, 4),
        /** Nothing consumed: the history is held, no snapshot slot is covered. */
        EMPTY(5, 0L, 4),
        /** actualLen beyond L clamps to L. */
        OVERLONG(5, 99L, 4),
        /** A negative actualLen clamps to zero. */
        NEGATIVE(5, -3L, 4),
        /** A one-tap kernel: no carried history at all (K - 1 = 0); driven only by stateless variants. */
        PREFILL_K1(7, 7L, 1);

        final int length;
        final long actualLen;
        final int kernel;

        Shape(int length, long actualLen, int kernel) {
            this.length = length;
            this.actualLen = actualLen;
            this.kernel = kernel;
        }

        /** The consumed steps: actualLen clamped into [0, L]. */
        long effective() {
            return Math.max(0L, Math.min((long) length, actualLen));
        }
    }

    /** Which operands and attributes the call carries. */
    enum Variant {
        BASE(true, true, true, 0, 0),
        NO_BIAS(false, true, true, 0, 0),
        NO_STATE(true, false, true, 0, 0),
        SILU(true, true, true, 1, 0),
        /** wFormat 1: the weights are [K, D]. */
        KERNEL_FIRST(true, true, true, 0, 1),
        SILU_KERNEL_FIRST(true, true, true, 1, 1),
        /** Any non-zero wFormat is [K, D] in native (`wFormat != 0`): 2 and -1 are the same layout as 1. */
        KERNEL_FIRST_TWO(true, true, true, 0, 2),
        KERNEL_FIRST_NEGATIVE(true, true, true, 0, -1),
        /** x and the weights alone (causal_conv1d only: with_prefix requires actualLen). */
        BARE(false, false, false, 0, 0);

        final boolean bias;
        final boolean state;
        final boolean actualLen;
        final int activation;
        final int wFormat;

        Variant(boolean bias, boolean state, boolean actualLen, int activation, int wFormat) {
            this.bias = bias;
            this.state = state;
            this.actualLen = actualLen;
            this.activation = activation;
            this.wFormat = wFormat;
        }
    }

    private static final Set<Shape> PRODUCTION_SHAPES = EnumSet.of(Shape.DECODE, Shape.PREFILL, Shape.PARTIAL);

    static DataType floating(DataType dtype) {
        return dtype.isFPType() ? dtype : Nd4j.defaultFloatingPointType();
    }

    // ------------------------------------------------------------------
    // lane parity
    // ------------------------------------------------------------------

    static Stream<Arguments> parityCases() {
        List<Arguments> out = new ArrayList<>();
        for (LaneUnderTest lane : LaneUnderTest.values()) {
            for (Form form : Form.values()) {
                // every storage-type combination at the three production shapes
                for (Types types : Types.values())
                    for (Shape shape : PRODUCTION_SHAPES)
                        out.add(Arguments.of(lane, form, types, shape, Variant.BASE));
                // FLOAT at the clamping and window edge shapes ...
                for (Shape shape : Shape.values())
                    if (!PRODUCTION_SHAPES.contains(shape) && shape != Shape.PREFILL_K1)
                        out.add(Arguments.of(lane, form, Types.FLOAT, shape, Variant.BASE));
                // ... a one-tap kernel, which carries no history, with the stateless variants ...
                out.add(Arguments.of(lane, form, Types.FLOAT, Shape.PREFILL_K1, Variant.NO_STATE));
                if (form != Form.WITH_PREFIX)
                    out.add(Arguments.of(lane, form, Types.FLOAT, Shape.PREFILL_K1, Variant.BARE));
                // ... and with every operand / attribute combination at the production shapes
                for (Variant variant : Variant.values()) {
                    if (variant == Variant.BASE) continue;
                    if (variant == Variant.BARE && form == Form.WITH_PREFIX) continue;
                    for (Shape shape : PRODUCTION_SHAPES) {
                        // no actualLen operand: the whole sequence is consumed, so PARTIAL repeats PREFILL
                        if (variant == Variant.BARE && shape == Shape.PARTIAL) continue;
                        out.add(Arguments.of(lane, form, Types.FLOAT, shape, variant));
                    }
                }
            }
        }
        return out.stream();
    }

    /**
     * The row at {@code types} / {@code shape} / {@code variant} through {@code lane}: bit-exact against native for
     * the activations, the retained history, and every covered prefix slot. The lane's census verdict for the row
     * decides what is proven: a taken row must run inside the lane, a declined one runs the native op and must
     * match it.
     */
    @ParameterizedTest(name = "{0}-{1}-{2}-{3}-{4}")
    @MethodSource("parityCases")
    void carriedConvolutionMatchesNative(LaneUnderTest lane, Form form, Types types, Shape shape, Variant variant) {
        lane.requireRunnable();
        final String row = form.row;
        if (types.mixed()) {
            // A mixed-storage case is an admission question per storage type; it runs where the lane takes each.
            for (DataType dtype : types.distinct())
                assumeTrue(lane.takes(row, dtype), lane + "/" + row + "/" + dtype + " is not taken ("
                        + lane.coverageVerdict(row, dtype) + "): a mixed-storage case needs every storage type taken");
        }
        final String context = lane + ":" + form + ":" + types + ":" + shape + ":" + variant;
        final Operands operands = operands(types, shape, variant);
        final INDArray[] expected = nativeEager(form, operands, variant);
        assertNativeContract(context, form, types, shape, variant, expected);

        final boolean previousDsp = InferenceSession.isDynamicShapePlanEnabled();
        final Runnable restoreEnvironment = lane.applyEnvironment();
        LaneUnderTest.LanePin pin = null;
        try (SameDiff sd = SameDiff.create()) {
            final SDVariable[] outs = build(sd, form, operands, variant);
            final String[] names = names(outs);
            final Map<String, INDArray> inputs = inputs(operands);
            InferenceSession.setDynamicShapePlanEnabled(true);
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);
            sd.setGraphExecutionMode(lane.mode);
            final String verdict = lane.coverageVerdict(row, types.x);
            // Pinned before the first, compiling call: PREFERRED (the lane, then native) for a DECLINE cell,
            // EXCLUSIVE for an admitted one (LaneUnderTest#pinForVerdict).
            pin = lane.pinForVerdict(sd, row, types.x, context);
            if (lane.declineFailsClosed(row, types.x)) {
                // A forced complete-lowering mode (TPU) cannot run the declined row native: it fails closed.
                lane.assertDeclineFailsClosed(sd, () -> sd.output(inputs, names), row, types.x, row, context);
                return;
            }
            Map<String, INDArray> first;
            try {
                first = sd.output(inputs, names);
            } catch (RuntimeException failure) {
                throw pin.attributed(failure, LaneUnderTest.declarableRoutingKey(row), context);
            }
            if ("DECLINE".equals(verdict)) {
                // The lane declines the row at this storage type (a missing primitive, a vendor lane): the plan
                // runs the native op, which is native bit for bit. The shared contract below then runs the plan past
                // freeze before it holds the plan to the decline.
                assertMatches(context + " (DECLINE: the native op runs)", form, shape, expected, fetch(outs, first));
            }
            lane.assertCoverageContract(sd, row, types.x,
                    () -> fetch(outs, sd.output(inputs, names)),
                    actual -> assertMatches(context, form, shape, expected, actual),
                    context);
        } finally {
            if (pin != null) pin.close();
            InferenceSession.setDynamicShapePlanEnabled(previousDsp);
            restoreEnvironment.run();
        }
    }

    // ------------------------------------------------------------------
    // census
    // ------------------------------------------------------------------

    static Stream<Arguments> laneRowCases() {
        List<Arguments> out = new ArrayList<>();
        for (LaneUnderTest lane : LaneUnderTest.values())
            for (String row : new String[]{CAUSAL_ROW, PREFIX_ROW}) out.add(Arguments.of(lane, row));
        return out.stream();
    }

    /** The calls that leave snapshot slots untouched: a prefill cut short, nothing consumed, a negative actualLen. */
    static Stream<Arguments> wholeSpaceSnapshotCases() {
        List<Arguments> out = new ArrayList<>();
        for (LaneUnderTest lane : WHOLE_SPACE_LANES)
            for (Shape shape : new Shape[]{Shape.PARTIAL, Shape.EMPTY, Shape.NEGATIVE})
                out.add(Arguments.of(lane, shape));
        return out.stream();
    }

    /**
     * Both rows are rows of the census on every lane (a row with no program is {@code NO_ROW}), and a lowering lane
     * that does not take a row at FLOAT says which primitive of the program it lacks.
     */
    @ParameterizedTest(name = "{0}-{1}")
    @MethodSource("laneRowCases")
    void rowIsACensusRowOnTheLane(LaneUnderTest lane, String row) {
        lane.requireCatalog();
        for (DataType dtype : CENSUS_DTYPES) {
            String cause = lane.coverageCause(row, dtype);
            assertFalse(cause.contains("NO_ROW") || cause.startsWith("no COVERAGE cell"),
                    lane + "/" + row + "/" + dtype + " has no census cell: " + cause);
            if ("DECLINE".equals(lane.coverageVerdict(row, dtype)))
                assertFalse(cause.trim().isEmpty(), lane + "/" + row + "/" + dtype + " is declined without a reason");
        }
        if (Arrays.asList(LOWERING_LANES).contains(lane) && !lane.takes(row, DataType.FLOAT)) {
            String cause = lane.coverageCause(row, DataType.FLOAT);
            assertTrue(PROGRAM_TOKEN.matcher(cause).find(),
                    lane + "/" + row + "/FLOAT is declined without naming the primitive it lacks: " + cause);
        }
    }

    /**
     * Integer storage is cast to the FLOAT compute type the op's own auto-cast uses -- in the lowering, never a
     * decline: a lane that takes the row at FLOAT takes it at INT32.
     */
    @ParameterizedTest(name = "{0}-{1}")
    @MethodSource("laneRowCases")
    void integerInputsAreLegalizedNotDeclined(LaneUnderTest lane, String row) {
        lane.requireCatalog();
        assumeTrue(lane.takes(row, DataType.FLOAT), lane + "/" + row + "/FLOAT is not taken: "
                + lane.coverageCause(row, DataType.FLOAT));
        assertTrue(lane.takes(row, DataType.INT32),
                lane + "/" + row + "/INT32 is declined although FLOAT is taken ("
                        + lane.coverageVerdict(row, DataType.INT32) + "): "
                        + lane.coverageCause(row, DataType.INT32));
    }

    /**
     * A whole-space lane stores each output whole, so the snapshot is SELECT(covered, element, 0): the zero of the
     * pre-zeroed output that native's not-FULLY_WRITING snapshot leaves in the slots beyond actualLen. The lane that
     * takes causal_conv1d takes causal_conv1d_with_prefix (the snapshot asks no primitive the convolution does
     * not), writes the covered slots native's bit for bit, and writes exactly +0.0 in every slot actualLen leaves
     * untouched.
     */
    @ParameterizedTest(name = "{0}-{1}")
    @MethodSource("wholeSpaceSnapshotCases")
    void wholeSpaceLaneSelectsTheZeroBaseBeyondActualLen(LaneUnderTest lane, Shape shape) {
        lane.requireRunnable();
        assumeTrue(lane.takes(CAUSAL_ROW, DataType.FLOAT), lane + "/" + CAUSAL_ROW + "/FLOAT is not taken: "
                + lane.coverageCause(CAUSAL_ROW, DataType.FLOAT));
        assertTrue(lane.takes(PREFIX_ROW, DataType.FLOAT),
                lane + "/" + PREFIX_ROW + "/FLOAT is declined although " + CAUSAL_ROW + "/FLOAT is taken ("
                        + lane.coverageVerdict(PREFIX_ROW, DataType.FLOAT) + "): "
                        + lane.coverageCause(PREFIX_ROW, DataType.FLOAT));
        final String context = lane + ":" + Form.WITH_PREFIX + ":" + Types.FLOAT + ":" + shape + ":" + Variant.BASE;
        final Operands operands = operands(Types.FLOAT, shape, Variant.BASE);
        final INDArray[] expected = nativeEager(Form.WITH_PREFIX, operands, Variant.BASE);
        final boolean previousDsp = InferenceSession.isDynamicShapePlanEnabled();
        final Runnable restoreEnvironment = lane.applyEnvironment();
        LaneUnderTest.LanePin pin = null;
        try (SameDiff sd = SameDiff.create()) {
            final SDVariable[] outs = build(sd, Form.WITH_PREFIX, operands, Variant.BASE);
            final String[] names = names(outs);
            final Map<String, INDArray> inputs = inputs(operands);
            InferenceSession.setDynamicShapePlanEnabled(true);
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);
            sd.setGraphExecutionMode(lane.mode);
            // Pinned EXCLUSIVE before the first, compiling call: the cell is admitted (asserted above).
            pin = lane.pinBeforeFirstCompile(sd, context);
            try {
                sd.output(inputs, names);
            } catch (RuntimeException failure) {
                throw pin.attributed(failure, LaneUnderTest.declarableRoutingKey(PREFIX_ROW), context);
            }
            lane.assertCoverageContract(sd, PREFIX_ROW, DataType.FLOAT,
                    () -> fetch(outs, sd.output(inputs, names)),
                    actual -> {
                        assertMatches(context, Form.WITH_PREFIX, shape, expected, actual);
                        for (int t = (int) shape.effective(); t < shape.length; t++) {
                            try (INDArray slot = actual[2].slice(t).dup()) {
                                final double[] values = slot.castTo(DataType.DOUBLE).data().asDouble();
                                for (int i = 0; i < values.length; i++)
                                    assertEquals(0L, Double.doubleToLongBits(values[i]),
                                            context + ": prefix[" + t + "] element " + i
                                                    + " beyond actualLen must be +0.0, not " + values[i]);
                            }
                        }
                    }, context);
        } finally {
            if (pin != null) pin.close();
            InferenceSession.setDynamicShapePlanEnabled(previousDsp);
            restoreEnvironment.run();
        }
    }

    // ------------------------------------------------------------------
    // operands, graph and comparison
    // ------------------------------------------------------------------

    /** The data the call is built from; bias, state and len are null when the variant carries none. */
    private static final class Operands {
        final INDArray x;
        final INDArray weight;
        final INDArray bias;
        final INDArray state;
        final INDArray len;

        Operands(INDArray x, INDArray weight, INDArray bias, INDArray state, INDArray len) {
            this.x = x;
            this.weight = weight;
            this.bias = bias;
            this.state = state;
            this.len = len;
        }
    }

    private static Operands operands(Types types, Shape shape, Variant variant) {
        final long[] xShape = {BATCH, shape.length, CHANNELS};
        final long[] weightShape = variant.wFormat == 0
                ? new long[]{CHANNELS, shape.kernel} : new long[]{shape.kernel, CHANNELS};
        final long[] stateShape = {BATCH, CHANNELS, shape.kernel - 1};
        final INDArray x = types.largeIntegers()
                ? largeIntegers(types.x, xShape, 1) : numbers(types.x, xShape, 1, 1.0, 21);
        final INDArray weight = numbers(types.weight, weightShape, 2, 0.5, 5);
        // the op requires the bias to be x's own dtype
        final INDArray bias = variant.bias ? numbers(types.x, new long[]{CHANNELS}, 3, 0.25, 5) : null;
        final INDArray state = variant.state ? numbers(types.state, stateShape, 4, 1.0, 21) : null;
        final INDArray len = variant.actualLen ? Nd4j.scalar(DataType.INT64, shape.actualLen) : null;
        return new Operands(x, weight, bias, state, len);
    }

    /** Deterministic values: floats in [-scale, scale), integers in [-span/2, span/2]. */
    private static INDArray numbers(DataType dtype, long[] shape, long salt, double scale, int span) {
        long n = 1;
        for (long d : shape) n *= d;
        if (dtype.isFPType()) {
            double[] data = new double[(int) n];
            for (int i = 0; i < n; i++) data[i] = scale * (((i * 37L + salt * 11L) % 101L) / 50.5 - 1.0);
            return Nd4j.createFromArray(data).reshape(shape).castTo(dtype);
        }
        int[] data = new int[(int) n];
        for (int i = 0; i < n; i++) data[i] = (int) ((i * 7L + salt * 3L) % span) - span / 2;
        return Nd4j.createFromArray(data).reshape(shape).castTo(dtype);
    }

    /** 2^24 + 1 .. 2^24 + 11: the odd values are not FLOAT-representable and round when legalized to FLOAT. */
    private static INDArray largeIntegers(DataType dtype, long[] shape, long salt) {
        long n = 1;
        for (long d : shape) n *= d;
        int[] data = new int[(int) n];
        for (int i = 0; i < n; i++) data[i] = (1 << 24) + 1 + (int) ((i * 5L + salt) % 11L);
        return Nd4j.createFromArray(data).reshape(shape).castTo(dtype);
    }

    /** The op over x (a placeholder), constant weights and bias, and placeholder state and actualLen. */
    private static SDVariable[] build(SameDiff sd, Form form, Operands operands, Variant variant) {
        final SDVariable x = sd.placeHolder("x", operands.x.dataType(), operands.x.shape());
        // sd.close() closes what it binds: bind copies
        final SDVariable weight = sd.constant("weight", operands.weight.dup());
        final SDVariable bias = operands.bias == null ? null : sd.constant("bias", operands.bias.dup());
        final SDVariable state = operands.state == null
                ? null : sd.placeHolder("state", operands.state.dataType(), operands.state.shape());
        final SDVariable len = operands.len == null ? null : sd.placeHolder("len", DataType.INT64);
        return form == Form.WITH_PREFIX
                ? sd.nn().causalConv1dWithPrefix(x, weight, bias, state, len, variant.activation, variant.wFormat)
                : sd.nn().causalConv1d(x, weight, bias, state, len, variant.activation, variant.wFormat);
    }

    private static Map<String, INDArray> inputs(Operands operands) {
        final Map<String, INDArray> inputs = new LinkedHashMap<>();
        inputs.put("x", operands.x);
        if (operands.state != null) inputs.put("state", operands.state);
        if (operands.len != null) inputs.put("len", operands.len);
        return inputs;
    }

    private static String[] names(SDVariable[] vars) {
        final String[] names = new String[vars.length];
        for (int i = 0; i < vars.length; i++) names[i] = vars[i].name();
        return names;
    }

    private static INDArray[] fetch(SDVariable[] outs, Map<String, INDArray> out) {
        final INDArray[] result = new INDArray[outs.length];
        for (int i = 0; i < outs.length; i++) result[i] = out.get(outs[i].name()).dup();
        return result;
    }

    /** Pure native reference: DSP off, platform helpers off -- the native op body only. */
    private static INDArray[] nativeEager(Form form, Operands operands, Variant variant) {
        final boolean dspWasEnabled = InferenceSession.isDynamicShapePlanEnabled();
        final Environment env = Nd4j.getEnvironment();
        final boolean helpersWereAllowed = env.helpersAllowed();
        InferenceSession.setDynamicShapePlanEnabled(false);
        env.allowHelpers(false);
        try (SameDiff sd = SameDiff.create()) {
            final SDVariable[] outs = build(sd, form, operands, variant);
            return fetch(outs, sd.output(inputs(operands), names(outs)));
        } finally {
            env.allowHelpers(helpersWereAllowed);
            InferenceSession.setDynamicShapePlanEnabled(dspWasEnabled);
        }
    }

    /** The output contract native itself answers, so a lane's dtype is held against the op's and not its own. */
    private static void assertNativeContract(String context, Form form, Types types, Shape shape, Variant variant,
                                             INDArray[] expected) {
        assertEquals(form.outputs, expected.length, context + ": output count");
        assertEquals(types.outputType(), expected[0].dataType(), context + ": native output dtype");
        assertArrayEquals(new long[]{BATCH, shape.length, CHANNELS}, expected[0].shape(),
                context + ": native output shape");
        assertEquals(types.stateType(variant.state), expected[1].dataType(), context + ": native state dtype");
        assertArrayEquals(new long[]{BATCH, CHANNELS, shape.kernel - 1}, expected[1].shape(),
                context + ": native state shape");
        if (form == Form.WITH_PREFIX) {
            assertEquals(types.stateType(variant.state), expected[2].dataType(), context + ": native prefix dtype");
            assertArrayEquals(new long[]{shape.length, BATCH, CHANNELS, shape.kernel - 1}, expected[2].shape(),
                    context + ": native prefix shape (time-leading)");
        }
    }

    private static void assertMatches(String context, Form form, Shape shape, INDArray[] expected,
                                      INDArray[] actual) {
        assertEquals(expected.length, actual.length, context + ": output count");
        assertBitExact(context, "output", expected[0], actual[0]);
        assertBitExact(context, "stateOut", expected[1], actual[1]);
        if (form == Form.WITH_PREFIX) {
            assertEquals(expected[2].dataType(), actual[2].dataType(), context + ": prefix dtype");
            assertArrayEquals(expected[2].shape(), actual[2].shape(), context + ": prefix shape");
            assertEquals(expected[2].isEmpty(), actual[2].isEmpty(), context + ": prefix emptiness");
            // Native writes only the slots t < min(actualLen, L); the rest are as supplied (framework-allocated
            // here) and are not compared as values. A stateless kernel (k == 1) carries an empty prefix: no slot
            // holds a value, so dtype and shape are the whole comparison.
            final int covered = expected[2].isEmpty() ? 0 : (int) shape.effective();
            for (int t = 0; t < covered; t++) {
                try (INDArray e = expected[2].slice(t).dup(); INDArray a = actual[2].slice(t).dup()) {
                    assertBitExact(context, "prefix[" + t + "]", e, a);
                }
            }
        }
    }

    private static void assertBitExact(String context, String label, INDArray expected, INDArray actual) {
        assertEquals(expected.dataType(), actual.dataType(), context + ": " + label + " dtype");
        assertArrayEquals(expected.shape(), actual.shape(), context + ": " + label + " shape");
        assertEquals(expected.isEmpty(), actual.isEmpty(), context + ": " + label + " emptiness");
        if (expected.isEmpty()) {
            // An empty output (the state of a stateless k == 1 kernel) has no data buffer; its dtype and shape,
            // checked above, are the whole comparison.
            return;
        }
        final double[] e = expected.castTo(DataType.DOUBLE).data().asDouble();
        final double[] a = actual.castTo(DataType.DOUBLE).data().asDouble();
        assertEquals(e.length, a.length, context + ": " + label + " length");
        for (int i = 0; i < e.length; i++) {
            assertEquals(Double.doubleToLongBits(e[i]), Double.doubleToLongBits(a[i]),
                    context + ": " + label + " is not bit-exact at " + i + " (native " + e[i] + ", lane " + a[i] + ")");
        }
    }
}
