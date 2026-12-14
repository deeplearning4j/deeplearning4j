/*
 * SPDX-License-Identifier: Apache-2.0
 */
package org.eclipse.deeplearning4j.nd4j.autodiff.samediff;

import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.diagnostics.DspDiagnostics;
import org.nd4j.autodiff.samediff.execution.DspHandle;
import org.nd4j.autodiff.samediff.internal.InferenceSession;
import org.nd4j.common.config.ND4JSystemProperties;
import org.nd4j.imports.NoOpNameFoundException;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.BaseReduceBoolOp;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.api.ops.impl.reduce.bool.All;
import org.nd4j.linalg.api.ops.impl.reduce.bool.Any;
import org.nd4j.linalg.api.ops.impl.reduce.bool.IsInf;
import org.nd4j.linalg.api.ops.impl.reduce.bool.IsNaN;
import org.nd4j.linalg.api.ops.random.BaseRandomOp;
import org.nd4j.linalg.api.ops.random.impl.Linspace;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.indexing.NDArrayIndex;
import org.nd4j.shade.guava.primitives.Doubles;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.List;
import java.util.Map;
import java.util.function.Supplier;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Native-oracle, replay and declared-dtype coverage for predicate folds and generated values.
 *
 * <p>Every cell is held to its lane's live coverage verdict. The compiled lanes (CPU-MLIR, Triton, Vulkan) emit every
 * cell. OpenVINO is a delegation lane (ADR-0184): it lowers the ops its vendor list names and supplies no native
 * region, so a cell is either taken (pinned, emitted and compared with native) or declined (DOUBLE and the 64-bit
 * integer storage types the CPU plugin has no exact op for, and any op the vendor list rejects), and a declined cell
 * runs as the plan's own mode compiled it, owned by no OpenVINO segment, with native's bits all the same. oneDNN
 * Graph is a delegation lane too (it runs no native region and supplies no op), and its mode requires complete
 * lowering: a cell it declines cannot run native under it, so the plan's first call must fail closed, quoting the
 * lane's own decline ({@link LaneUnderTest#assertDeclineFailsClosed}), and nothing is compared.
 */
class RandomBoolReductionLaneParityTest {
    /** Calls a declined cell makes: past the plan's warm-up, its freeze, and one replay. */
    private static final int DECLINED_RUNS = 4;
    private static final LaneUnderTest[] LANES = {LaneUnderTest.CPU_MLIR, LaneUnderTest.TRITON,
            LaneUnderTest.VULKAN, LaneUnderTest.OPENVINO, LaneUnderTest.ONEDNN_GRAPH, LaneUnderTest.MLX};
    private static final DataType[] FLOATS = {DataType.FLOAT, DataType.DOUBLE, DataType.HALF, DataType.BFLOAT16};
    private static final DataType[] INTEGERS = {DataType.BYTE, DataType.SHORT, DataType.INT, DataType.LONG,
            DataType.UBYTE, DataType.UINT16, DataType.UINT32, DataType.UINT64};
    private static final String[] PREDICATES = {"Any", "All", "IsFinite", "IsInfOrNan", "IsNan", "IsInf",
            "IsPositive", "IsNegative"};
    private boolean helpers;
    private boolean dsp;
    private String dspProperty;
    private long root;
    private long node;
    private DspDiagnostics.Scope diagnostics;

    @BeforeEach
    void enableDsp() {
        helpers = Nd4j.getEnvironment().helpersAllowed();
        dsp = InferenceSession.isDynamicShapePlanEnabled();
        dspProperty = System.getProperty(ND4JSystemProperties.DYNAMIC_SHAPE_PLAN_ENABLED);
        root = Nd4j.getRandom().rootState();
        node = Nd4j.getRandom().nodeState();
        Nd4j.getEnvironment().allowHelpers(false);
        System.setProperty(ND4JSystemProperties.DYNAMIC_SHAPE_PLAN_ENABLED, "true");
        InferenceSession.setDynamicShapePlanEnabled(true);
        int level = Nd4j.getNativeOps().dspDiagGetLevel();
        diagnostics = DspDiagnostics.scope(DspDiagnostics.COMPILE | DspDiagnostics.FUSION
                | DspDiagnostics.JIT | DspDiagnostics.FALLBACK | LaneUnderTest.VULKAN.proofDiagnosticCategories());
        DspDiagnostics.setLevel(Math.max(level, DspDiagnostics.LEVEL_DETAILED));
    }

    @AfterEach
    void restore() {
        if (diagnostics != null) diagnostics.close();
        Nd4j.getRandom().setStates(root, node);
        Nd4j.getEnvironment().allowHelpers(helpers);
        InferenceSession.setDynamicShapePlanEnabled(dsp);
        if (dspProperty == null) System.clearProperty(ND4JSystemProperties.DYNAMIC_SHAPE_PLAN_ENABLED);
        else System.setProperty(ND4JSystemProperties.DYNAMIC_SHAPE_PLAN_ENABLED, dspProperty);
    }

    static Stream<Arguments> predicateCases() {
        List<Arguments> cases = new ArrayList<>();
        List<DataType> types = new ArrayList<>(Arrays.asList(FLOATS));
        types.addAll(Arrays.asList(INTEGERS));
        types.add(DataType.BOOL);
        for (LaneUnderTest lane : LANES)
            for (DataType type : types)
                for (String predicate : PREDICATES)
                    for (int length : new int[] {0, 1, 65, 257})
                        cases.add(Arguments.of(lane, predicate, type, length));
        return cases.stream();
    }

    // These four native REDUCE_BOOL identities have no named Java wrapper.
    private static class Finite extends Any {
        Finite(SameDiff sd, SDVariable x) { super(sd, x, new long[] {1}); }
        Finite(INDArray x) { super(x, 1); }
        @Override public int opNum() { return 2; }
        @Override public String opName() { return "isfinite"; }
    }
    private static class InfOrNan extends Any {
        InfOrNan(SameDiff sd, SDVariable x) { super(sd, x, new long[] {1}); }
        InfOrNan(INDArray x) { super(x, 1); }
        @Override public int opNum() { return 3; }
        @Override public String opName() { return "isinf_or_nan"; }
    }
    private static class Positive extends Any {
        Positive(SameDiff sd, SDVariable x) { super(sd, x, new long[] {1}); }
        Positive(INDArray x) { super(x, 1); }
        @Override public int opNum() { return 6; }
        @Override public String opName() { return "ispositive"; }
    }
    private static class Negative extends Any {
        Negative(SameDiff sd, SDVariable x) { super(sd, x, new long[] {1}); }
        Negative(INDArray x) { super(x, 1); }
        @Override public int opNum() { return 7; }
        @Override public String opName() { return "isnegative"; }
    }

    private static BaseReduceBoolOp predicate(String name, SameDiff sd, SDVariable x) {
        switch (name) {
            case "Any": return new Any(sd, x, new long[] {1});
            case "All": return new All(sd, x, new long[] {1});
            case "IsFinite": return new Finite(sd, x);
            case "IsInfOrNan": return new InfOrNan(sd, x);
            case "IsNan": return new IsNaN(sd, x, new long[] {1});
            case "IsInf": return new IsInf(sd, x, new long[] {1});
            case "IsPositive": return new Positive(sd, x);
            case "IsNegative": return new Negative(sd, x);
            default: throw new IllegalArgumentException(name);
        }
    }

    private static BaseReduceBoolOp predicate(String name, INDArray x) {
        switch (name) {
            case "Any": return new Any(x, 1);
            case "All": return new All(x, 1);
            case "IsFinite": return new Finite(x);
            case "IsInfOrNan": return new InfOrNan(x);
            case "IsNan": return new IsNaN(x, 1);
            case "IsInf": return new IsInf(x, 1);
            case "IsPositive": return new Positive(x);
            case "IsNegative": return new Negative(x);
            default: throw new IllegalArgumentException(name);
        }
    }

    private static void configure(SameDiff sd, LaneUnderTest lane) {
        sd.setGraphExecutionMode(lane.mode);
        sd.setDspAutoCompileEnabled(true);
        sd.setDspNativeAutoCompileEnabled(true);
    }

    /**
     * Runs {@code call}'s plan on {@code lane}, held to the lane's census verdict on {@code row} at {@code dtype}.
     * Returns the plan's first result, or null for a cell the lane declines under a mode that requires complete
     * lowering: that plan fails closed ({@link LaneUnderTest#assertDeclineFailsClosed}), nothing runs, and the caller
     * compares nothing.
     */
    private static INDArray execute(LaneUnderTest lane, SameDiff sd, String row, String opName, DataType dtype,
            Supplier<INDArray> call, String context) {
        String verdict = lane.coverageVerdict(row, dtype);
        // The scope (enableDsp) records for the whole test and nothing else empties the ring: clear it here, so the
        // report below holds this call's plan alone, never an earlier test's or case's events. Every caller's first
        // plan call is the one below.
        DspDiagnostics.clear();
        if (lane == LaneUnderTest.CPU_MLIR || lane == LaneUnderTest.TRITON || lane == LaneUnderTest.VULKAN)
            assertEquals("CENTRAL_TYPED_ADMISSION", verdict, context + ": compiled admission");
        else if (lane == LaneUnderTest.OPENVINO || lane == LaneUnderTest.ONEDNN_GRAPH)
            assertTrue("CENTRAL_TYPED_ADMISSION".equals(verdict) || "DECLINE".equals(verdict),
                    context + ": a delegation lane takes a cell or declines it and never supplies it, got " + verdict);
        else assertTrue("CENTRAL_TYPED_ADMISSION".equals(verdict) || "SUPPLY".equals(verdict),
                context + ": must be admitted, got " + verdict);
        if (lane.declineFailsClosed(row, dtype)) {
            // The lane's mode lowers every range or fails the plan: a cell the census declines cannot run native
            // under it, so the case holds the plan to that loud failure naming the lane's own decline.
            lane.assertDeclineFailsClosed(sd, call, row, dtype, opName, context);
            return null;
        }
        if ("DECLINE".equals(verdict))
            return runDeclined(lane, sd, call, context + " (declined: " + lane.coverageCause(row, dtype) + ")");
        INDArray result = lane.executeInLane(sd, call, context);
        lane.assertCoverageVerdict(sd.dsp(), opName, verdict, null, Collections.emptyList(),
                DspDiagnostics.getJsonReport(), context);
        return result;
    }

    /**
     * A cell the delegation lane declines runs as the plan's own mode compiled it: the plan is driven past its
     * warm-up and freeze, and no segment of it is owned by the lane. The result is native's, which every caller then
     * holds to eager native bit for bit.
     */
    private static INDArray runDeclined(LaneUnderTest lane, SameDiff sd, Supplier<INDArray> call, String context) {
        INDArray result = null;
        for (int run = 0; run < DECLINED_RUNS; run++) result = call.get();
        DspHandle handle = sd.dsp();
        if (handle.isCompiled()) {
            for (int segment = 0; segment < handle.numSegments(); segment++) {
                String owner = handle.segmentCompiledBackend(segment);
                assertFalse(lane.ownsCompiledSegment(owner), context + ": the lane declines this cell yet owns segment "
                        + segment + " ('" + owner + "')");
            }
        }
        return result;
    }

    @ParameterizedTest(name = "{0} reduce_bool/{1} {2} length={3}")
    @MethodSource("predicateCases")
    void predicateFoldMatchesNative(LaneUnderTest lane, String name, DataType dtype, int length) {
        lane.requireRunnable();
        Runnable restoreLane = lane.applyEnvironment();
        String context = lane + " reduce_bool/" + name + " " + dtype + " length=" + length;
        try (INDArray parent = Nd4j.zeros(dtype, 4, 2L * length);
             INDArray input = length == 0 ? parent.dup() : parent.get(NDArrayIndex.all(),
                     NDArrayIndex.interval(0, 2, 2L * length));
             SameDiff sd = SameDiff.create()) {
            // Zero-only, negative-only, nonzero-only, and exceptional rows distinguish
            // mapping the original value from classifying an already-boolean conversion.
            for (int j = 0; j < length; j++) {
                input.putScalar(1, j, -2.0);
                input.putScalar(2, j, j % 2 == 0 ? -1.0 : 1.0);
                double exceptional = j % 3 == 0 ? Double.NaN
                        : j % 3 == 1 ? Double.POSITIVE_INFINITY : Double.NEGATIVE_INFINITY;
                input.putScalar(3, j, dtype.isFPType() ? exceptional : j % 2);
            }
            configure(sd, lane);
            SDVariable x = sd.placeHolder("values", dtype, input.shape());
            BaseReduceBoolOp op = predicate(name, sd, x);
            SDVariable out = op.outputVariable();
            sd.setOutputs(out.name());
            Map<String, INDArray> feeds = Map.of("values", input);
            try (INDArray expected = Nd4j.getExecutioner().exec(predicate(name, input))) {
                INDArray actual = execute(lane, sd, "reduce_bool/" + name, op.opName(), dtype,
                        () -> sd.outputSingle(feeds, out.name()), context);
                if (actual == null) return;  // failed closed: nothing ran
                assertEquals(DataType.BOOL, actual.dataType(), context);
                KernelCatalogComparison.assertBitExact(context, expected, actual);
                if (length == 0) {
                    try (INDArray identity = Nd4j.valueArrayOf(expected.shape(), name.equals("All") ? 1 : 0,
                            DataType.BOOL)) {
                        KernelCatalogComparison.assertBitExact(context + ": native empty identity", identity, actual);
                    }
                }
                for (int replay = 0; replay < 3; replay++)
                    KernelCatalogComparison.assertBitExact(context + " replay=" + replay, expected,
                            sd.outputSingle(feeds, out.name()));
            }
        } finally {
            restoreLane.run();
        }
    }

    static Stream<Arguments> samplerCases() {
        List<Arguments> cases = new ArrayList<>();
        for (LaneUnderTest lane : LANES) {
            for (String row : new String[] {"random_bernoulli", "random_exponential", "random_normal", "randomuniform"}) {
                List<DataType> types = new ArrayList<>(Arrays.asList(FLOATS));
                if (row.equals("randomuniform")) types.addAll(Arrays.asList(INTEGERS));
                for (DataType type : types)
                    for (int length : new int[] {1, 65, 257}) cases.add(Arguments.of(lane, row, type, length));
            }
        }
        return cases.stream();
    }

    private static class Sample extends DynamicCustomOp {
        private final DataType dtype;
        Sample(SameDiff sd, String row, SDVariable shape, DataType dtype, double[] parameters) {
            this(sd, row, new SDVariable[] {shape}, dtype, parameters);
        }
        Sample(SameDiff sd, String row, SDVariable[] inputs, DataType dtype, double[] parameters) {
            super(row, sd, inputs);
            this.dtype = dtype;
            addTArgument(parameters);
            addDArgument(dtype);
            if (row.equals("randomuniform")) addIArgument(dtype.toInt());
        }
        @Override public List<DataType> calculateOutputDataTypes(List<DataType> inputs) {
            return Collections.singletonList(dtype);
        }
    }

    private static void sameBits(INDArray expected, INDArray actual, String context) {
        assertEquals(expected.dataType(), actual.dataType(), context);
        assertArrayEquals(expected.shape(), actual.shape(), context);
        try (INDArray e = expected.dup('c'); INDArray a = actual.dup('c')) {
            assertArrayEquals(e.data().asBytes(), a.data().asBytes(), context);
        }
    }

    @ParameterizedTest(name = "{0} {1} {2} length={3}")
    @MethodSource("samplerCases")
    void samplerBitsAndStateMatchNative(LaneUnderTest lane, String row, DataType dtype, int length) {
        lane.requireRunnable();
        Runnable restoreLane = lane.applyEnvironment();
        String context = lane + " " + row + " " + dtype + " length=" + length;
        double[] parameters = row.equals("random_bernoulli") ? new double[] {0.375}
                : row.equals("random_exponential") ? new double[] {1.25}
                : row.equals("random_normal") ? new double[] {0.0, 1.0} : new double[] {0.0, 7.0};
        try (INDArray shape = Nd4j.createFromArray((long) length);
             INDArray expected = Nd4j.createUninitialized(dtype, length);
             SameDiff sd = SameDiff.create()) {
            configure(sd, lane);
            Sample sample = new Sample(sd, row, sd.constant("shape", shape), dtype, parameters);
            SDVariable out = sample.outputVariable();
            sd.setOutputs(out.name());
            Supplier<INDArray> call = () -> sd.outputSingle(Collections.emptyMap(), out.name());
            if (execute(lane, sd, row, row, dtype, call, context) == null) return;  // failed closed: nothing ran
            for (int replay = 0; replay < 4; replay++) {
                Nd4j.getRandom().setSeed(1234567L + replay);
                long beforeRoot = Nd4j.getRandom().rootState();
                long beforeNode = Nd4j.getRandom().nodeState();
                DynamicCustomOp nativeOp = DynamicCustomOp.builder(row).addInputs(shape).addOutputs(expected)
                        .addFloatingPointArguments(Doubles.asList(parameters)).build();
                nativeOp.addDArgument(dtype);
                if (row.equals("randomuniform")) nativeOp.addIArgument(dtype.toInt());
                Nd4j.exec(nativeOp);
                long expectedRoot = Nd4j.getRandom().rootState();
                long expectedNode = Nd4j.getRandom().nodeState();
                Nd4j.getRandom().setStates(beforeRoot, beforeNode);
                sameBits(expected, call.get(), context + " replay=" + replay);
                assertEquals(expectedRoot, Nd4j.getRandom().rootState(), context + ": root");
                assertEquals(expectedNode, Nd4j.getRandom().nodeState(), context + ": node");
            }
        } finally {
            restoreLane.run();
        }
    }

    static Stream<Arguments> customInputCases() {
        List<Arguments> cases = new ArrayList<>();
        for (LaneUnderTest lane : LANES)
            for (String form : new String[] {"random_bernoulli", "random_exponential", "random_normal", "randomuniform",
                    "randomuniform/min"})
                for (DataType dtype : new DataType[] {DataType.FLOAT, DataType.DOUBLE})
                    for (int length : new int[] {1, 65}) cases.add(Arguments.of(lane, form, dtype, length));
        return cases.stream();
    }

    /**
     * The custom samplers' tensor inputs as native reads them. random_bernoulli, random_exponential and random_normal
     * read their tArgs alone (bernoulli.cpp:34, exponential.cpp:35, normal.cpp:35): the extra tensor, which would change
     * every element were it read, must leave the tArg-only result. randomuniform takes min and max from inputs 1 and 2
     * when fewer than two tArgs are given (uniform.cpp:50-73): one tArg here, so the tensors decide, and with the min
     * alone the max is DataTypeUtils::max&lt;T&gt;() (helpers/cpu/random.cpp:141-143).
     */
    @ParameterizedTest(name = "{0} {1} {2} with tensor inputs length={3}")
    @MethodSource("customInputCases")
    void customSamplerInputsFollowNative(LaneUnderTest lane, String form, DataType dtype, int length) {
        lane.requireRunnable();
        Runnable restoreLane = lane.applyEnvironment();
        boolean uniform = form.startsWith("randomuniform");
        boolean minOnly = form.equals("randomuniform/min");
        String row = uniform ? "randomuniform" : form;
        String context = lane + " " + form + " " + dtype + " with tensor inputs length=" + length;
        double[] parameters = uniform ? new double[] {9.0}
                : row.equals("random_bernoulli") ? new double[] {0.375}
                : row.equals("random_exponential") ? new double[] {1.25} : new double[] {0.0, 1.0};
        try (INDArray shape = Nd4j.createFromArray((long) length);
             INDArray first = uniform ? Nd4j.scalar(dtype, -3.0) : Nd4j.valueArrayOf(new long[] {length}, 0.9, dtype);
             INDArray second = Nd4j.scalar(dtype, uniform ? 5.0 : 0.25);
             INDArray expected = Nd4j.createUninitialized(dtype, length);
             SameDiff sd = SameDiff.create()) {
            configure(sd, lane);
            List<SDVariable> inputs = new ArrayList<>();
            inputs.add(sd.constant("shape", shape));
            inputs.add(sd.constant("first", first));
            if (!minOnly) inputs.add(sd.constant("second", second));
            double[] graphParameters = minOnly ? new double[0] : parameters;
            Sample sample = new Sample(sd, row, inputs.toArray(new SDVariable[0]), dtype, graphParameters);
            SDVariable out = sample.outputVariable();
            sd.setOutputs(out.name());
            Supplier<INDArray> call = () -> sd.outputSingle(Collections.emptyMap(), out.name());
            if (execute(lane, sd, row, row, dtype, call, context) == null) return;  // failed closed: nothing ran
            for (int replay = 0; replay < 4; replay++) {
                Nd4j.getRandom().setSeed(2468013L + replay);
                long beforeRoot = Nd4j.getRandom().rootState();
                long beforeNode = Nd4j.getRandom().nodeState();
                // The samplers' oracle is the tArg-only call; randomuniform's runs native with the same tensors.
                DynamicCustomOp.DynamicCustomOpsBuilder builder = DynamicCustomOp.builder(row).addOutputs(expected)
                        .addFloatingPointArguments(Doubles.asList(graphParameters));
                if (!uniform) builder.addInputs(shape);
                else if (minOnly) builder.addInputs(shape, first);
                else builder.addInputs(shape, first, second);
                DynamicCustomOp nativeOp = builder.build();
                nativeOp.addDArgument(dtype);
                if (uniform) nativeOp.addIArgument(dtype.toInt());
                Nd4j.exec(nativeOp);
                long expectedRoot = Nd4j.getRandom().rootState();
                long expectedNode = Nd4j.getRandom().nodeState();
                Nd4j.getRandom().setStates(beforeRoot, beforeNode);
                sameBits(expected, call.get(), context + " replay=" + replay);
                assertEquals(expectedRoot, Nd4j.getRandom().rootState(), context + ": root");
                assertEquals(expectedNode, Nd4j.getRandom().nodeState(), context + ": node");
            }
        } finally {
            restoreLane.run();
        }
    }

    /** A legacy random op's graph call: its opNum, Java name and functor, data operands, then its parameters. */
    private static final class LegacyCall {
        final int number;
        final String name;
        final String functor;
        final int data;
        final double[] parameters;

        LegacyCall(int number, String name, String functor, int data, double... parameters) {
            this.number = number;
            this.name = name;
            this.functor = functor;
            this.data = data;
            this.parameters = parameters;
        }

        @Override public String toString() { return functor; }
    }

    private static final LegacyCall[] LEGACY_CALLS = {
            new LegacyCall(0, "distribution_uniform", "UniformDistribution", 0, -1.5, 2.5),
            new LegacyCall(1, "dropout", "DropOut", 1, 0.625),
            new LegacyCall(2, "dropout_inverted", "DropOutInverted", 1, 0.625),
            new LegacyCall(3, "probablistic_merge", "ProbablisticMerge", 2, 0.375),
            new LegacyCall(6, "distribution_gaussian", "GaussianDistribution", 0, 0.5, 2.0),
            new LegacyCall(7, "distribution_bernoulli", "BernoulliDistribution", 0, 0.375),
            new LegacyCall(10, "distribution_lognormal", "LogNormalDistribution", 0, 0.25, 0.5),
            new LegacyCall(11, "distribution_truncated", "TruncatedNormalDistribution", 0, 0.25, 1.5),
            new LegacyCall(12, "alpha_dropout", "AlphaDropOut", 1, 0.75, 1.25, -0.5, -1.75),
            new LegacyCall(13, "distribution_exponential", "ExponentialDistribution", 0, 1.25),
            new LegacyCall(14, "distribution_exponential_inv", "ExponentialDistributionInv", 0, 1.25),
            new LegacyCall(15, "distribution_poisson", "PoissonDistribution", 0, 3.5),
            new LegacyCall(16, "distribution_gamma", "GammaDistribution", 0, 2.0, 1.5)};

    /** Bernoulli with a p no float holds exactly, for the parameter stored in the other floating type. */
    private static final LegacyCall INEXACT_BERNOULLI =
            new LegacyCall(7, "distribution_bernoulli", "BernoulliDistribution", 0, 0.3);

    /**
     * Bernoulli in DOUBLE with a scalar DOUBLE p tensor runs on p's bits (BERNOULLI_WORDS, a TAKE of storage bits): every
     * case of its in-kernel threshold -- NaN and a negative p keep nothing, -0 / +0 / a subnormal keep k = 0 alone, a tiny
     * normal p, p = 1 - 2^-53 whose floor carries into 2^52, and p >= 1 / +inf keep everything.
     */
    private static final double[] BERNOULLI_WORD_PROBABILITIES = {0.0, -0.0, -0.25, Double.NaN, Double.MIN_VALUE,
            0x1.0p-60, 0.3, Math.nextDown(1.0), 1.0, 1.5, Double.POSITIVE_INFINITY, Double.NEGATIVE_INFINITY,
            // a HALF subnormal and an E4M3 subnormal: the narrower formats' subnormals are not below 2^-52
            0x1.0p-20, 0x1.0p-8};

    /** Every floating storage p is read from (native's arg->e&lt;double&gt;(0)): its bits, as the double of its value. */
    private static final DataType[] BERNOULLI_WORD_FLOAT_TYPES = {DataType.DOUBLE, DataType.FLOAT, DataType.HALF,
            DataType.BFLOAT16, DataType.FLOAT8, DataType.FLOAT8_E5M2};

    /** An integer or BOOL p: negative keeps nothing, 0 keeps k = 0 alone, >= 1 keeps everything. */
    private static final double[] BERNOULLI_WORD_INTEGERS = {-3.0, 0.0, 1.0, 7.0};
    private static final DataType[] BERNOULLI_WORD_INTEGER_TYPES = {DataType.INT, DataType.LONG, DataType.BOOL};

    static Stream<Arguments> legacyScalarParameterCases() {
        List<Arguments> cases = new ArrayList<>();
        for (LaneUnderTest lane : LANES) {
            for (LegacyCall call : LEGACY_CALLS)
                for (DataType dtype : new DataType[] {DataType.FLOAT, DataType.DOUBLE})
                    for (int length : new int[] {1, 65}) cases.add(Arguments.of(lane, call, dtype, dtype, length));
            // Native converts a parameter of any storage with arg->e<T>(0) (LegacyRandomOp.cpp:163).
            cases.add(Arguments.of(lane, INEXACT_BERNOULLI, DataType.FLOAT, DataType.DOUBLE, 65));
            cases.add(Arguments.of(lane, INEXACT_BERNOULLI, DataType.DOUBLE, DataType.FLOAT, 65));
            for (DataType parameterType : BERNOULLI_WORD_FLOAT_TYPES)
                for (double p : BERNOULLI_WORD_PROBABILITIES)
                    cases.add(Arguments.of(lane,
                            new LegacyCall(7, "distribution_bernoulli", "BernoulliDistribution", 0, p),
                            DataType.DOUBLE, parameterType, 65));
            for (DataType parameterType : BERNOULLI_WORD_INTEGER_TYPES)
                for (double p : BERNOULLI_WORD_INTEGERS)
                    cases.add(Arguments.of(lane,
                            new LegacyCall(7, "distribution_bernoulli", "BernoulliDistribution", 0, p),
                            DataType.DOUBLE, parameterType, 65));
        }
        return cases.stream();
    }

    /**
     * A legacy random op as the graph runs it (LegacyRandomOp::validateAndExecute_): input 0 is the data operand x, or
     * for a generator the vector whose extents the output takes; y follows for merge; the parameters follow as scalar
     * inputs, read as arg->e&lt;T&gt;(0). The oracle is the eager native call with those parameters, converted to T, as
     * its extra arguments: the same functor over the same generator state.
     */
    @ParameterizedTest(name = "{0} {1} {2} parameters={3} length={4}")
    @MethodSource("legacyScalarParameterCases")
    void legacyScalarParameterTensorsMatchNative(LaneUnderTest lane, LegacyCall call, DataType dtype,
            DataType parameterType, int length) {
        lane.requireRunnable();
        Runnable restoreLane = lane.applyEnvironment();
        String row = "random/" + call.functor;
        String context = lane + " " + row + " " + dtype + " parameters=" + parameterType + " length=" + length;
        // Each parameter held in its own storage, and the value native's arg->e<T>(0) reads from it: the oracle's
        // extra argument.
        double[] converted = new double[call.parameters.length];
        INDArray[] parameters = new INDArray[call.parameters.length];
        for (int i = 0; i < converted.length; i++) {
            parameters[i] = Nd4j.scalar(DataType.DOUBLE, call.parameters[i]).castTo(parameterType);
            converted[i] = parameters[i].castTo(dtype).getDouble(0);
        }
        try (INDArray x = Nd4j.arange(1.0, length + 1.0).castTo(dtype);
             INDArray y = x.mul(-2.0);
             INDArray expected = Nd4j.createUninitialized(dtype, length);
             SameDiff sd = SameDiff.create()) {
            configure(sd, lane);
            List<SDVariable> inputs = new ArrayList<>();
            inputs.add(sd.constant("x", x));
            if (call.data > 1) inputs.add(sd.constant("y", y));
            for (int i = 0; i < call.parameters.length; i++)
                inputs.add(sd.constant("p" + i, parameters[i]));
            LegacyRandom op = new LegacyRandom(sd, call.number, call.name, dtype, inputs.toArray(new SDVariable[0]));
            SDVariable out = op.outputVariable();
            sd.setOutputs(out.name());
            Supplier<INDArray> run = () -> sd.outputSingle(Collections.emptyMap(), out.name());
            INDArray first = execute(lane, sd, row, call.name, dtype, run, context);
            if (first == null) return;  // failed closed: nothing ran
            for (int replay = 0; replay < 4; replay++) {
                Nd4j.getRandom().setSeed(7654321L + replay);
                long beforeRoot = Nd4j.getRandom().rootState();
                long beforeNode = Nd4j.getRandom().nodeState();
                LegacyRandom nativeOp = new LegacyRandom(call.number, call.name, call.data > 0 ? x : null,
                        call.data > 1 ? y : null, expected, converted);
                Nd4j.getExecutioner().exec(nativeOp, Nd4j.getRandom());
                long expectedRoot = Nd4j.getRandom().rootState();
                long expectedNode = Nd4j.getRandom().nodeState();
                Nd4j.getRandom().setStates(beforeRoot, beforeNode);
                KernelCatalogComparison.assertLaneMatchesNative(lane, Collections.singletonList(row),
                        context + " replay=" + replay, expected, run.get());
                assertEquals(expectedRoot, Nd4j.getRandom().rootState(), context + ": root");
                assertEquals(expectedNode, Nd4j.getRandom().nodeState(), context + ": node");
            }
        } finally {
            restoreLane.run();
        }
    }

    /** A legacy random op by number: graph inputs in SameDiff, or eager arrays with extra arguments. */
    private static final class LegacyRandom extends BaseRandomOp {
        private final int number;
        private final String name;

        LegacyRandom(SameDiff sd, int number, String name, DataType dtype, SDVariable... inputs) {
            this.sameDiff = sd;
            this.number = number;
            this.name = name;
            this.dataType = dtype;
            setInstanceId();
            String[] names = new String[inputs.length];
            for (int i = 0; i < inputs.length; i++) names[i] = inputs[i].name();
            sd.addArgsFor(names, this);
        }

        LegacyRandom(int number, String name, INDArray x, INDArray y, INDArray z, double[] extraArguments) {
            super(x, y, z);
            this.number = number;
            this.name = name;
            this.dataType = z.dataType();
            this.extraArgs = Doubles.asList(extraArguments).toArray();
        }

        @Override public int opNum() { return number; }
        @Override public String opName() { return name; }
        @Override public String onnxName() { throw new NoOpNameFoundException("No onnx op for " + name); }
        @Override public String tensorflowName() { throw new NoOpNameFoundException("No tensorflow op for " + name); }
        @Override public List<SDVariable> doDiff(List<SDVariable> grads) { return Collections.emptyList(); }
    }

    private static class Sequence extends Linspace {
        Sequence(SameDiff sd, DataType dtype, double from, double to, int length, double step) {
            super(sd, from, to, length);
            this.dataType = dtype;
            this.extraArgs = new Object[] {from, to, step};
        }
        @Override public List<DataType> calculateOutputDataTypes(List<DataType> inputs) {
            return Collections.singletonList(dataType);
        }
    }

    static Stream<Arguments> linspaceCases() {
        List<Arguments> cases = new ArrayList<>();
        for (LaneUnderTest lane : LANES)
            for (DataType type : FLOATS)
                for (double step : new double[] {0.0, 0.125, -0.375})
                    for (int length : new int[] {1, 65, 257, 513, 4097}) cases.add(Arguments.of(lane, type, step, length));
        return cases.stream();
    }

    @ParameterizedTest(name = "{0} random/Linspace {1} step={2} length={3}")
    @MethodSource("linspaceCases")
    void legacyLinspaceMatchesNative(LaneUnderTest lane, DataType dtype, double step, int length) {
        lane.requireRunnable();
        Runnable restoreLane = lane.applyEnvironment();
        String context = lane + " random/Linspace " + dtype + " step=" + step + " length=" + length;
        try (INDArray expected = Nd4j.createUninitialized(dtype, length); SameDiff sd = SameDiff.create()) {
            configure(sd, lane);
            Sequence sequence = new Sequence(sd, dtype, -1.125, 2.375, length, step);
            SDVariable out = sequence.outputVariable();
            sd.setOutputs(out.name());
            Nd4j.getExecutioner().exec(new Linspace(expected, -1.125, 2.375, step));
            Supplier<INDArray> call = () -> sd.outputSingle(Collections.emptyMap(), out.name());
            INDArray first = execute(lane, sd, "random/Linspace", sequence.opName(), dtype, call, context);
            if (first == null) return;  // failed closed: nothing ran
            sameSequence(expected, first, context);
            for (int replay = 0; replay < 3; replay++) sameSequence(expected, call.get(), context + " replay=" + replay);
        } finally {
            restoreLane.run();
        }
    }

    private static void sameSequence(INDArray expected, INDArray actual, String context) {
        assertEquals(expected.dataType(), actual.dataType(), context);
        assertArrayEquals(expected.shape(), actual.shape(), context);
        for (long i = 0; i < expected.length(); i++) {
            double reference = expected.getDouble(i);
            double value = actual.getDouble(i);
            // Legacy singleton interpolation is 0/0. Its NaN payload is not
            // specified; every non-NaN value (including signed zero) is exact.
            if (Double.isNaN(reference)) assertTrue(Double.isNaN(value), context + " element=" + i);
            else assertEquals(Double.doubleToRawLongBits(reference), Double.doubleToRawLongBits(value),
                    context + " element=" + i);
        }
    }
}
