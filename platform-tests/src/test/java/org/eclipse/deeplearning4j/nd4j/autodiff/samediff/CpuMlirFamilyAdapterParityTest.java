/* SPDX-License-Identifier: Apache-2.0 */
package org.eclipse.deeplearning4j.nd4j.autodiff.samediff;

import java.util.LinkedHashMap;
import java.util.Map;
import java.util.function.Function;
import java.util.stream.Stream;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.execution.BackendPlanManager;
import org.nd4j.autodiff.samediff.execution.DspHandle;
import org.nd4j.autodiff.samediff.internal.InferenceSession;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.api.ops.impl.transforms.custom.TokenSample;
import org.nd4j.linalg.api.ops.impl.transforms.custom.DotProductAttention;
import org.nd4j.linalg.api.ops.impl.transforms.custom.DotProductAttentionBp;
import org.nd4j.linalg.api.ops.impl.transforms.custom.RmsNormLinear;
import org.nd4j.linalg.api.ops.impl.transforms.custom.FusedGemmSwiglu;
import org.nd4j.linalg.api.ops.impl.reduce.bp.CumSumBp;
import org.nd4j.linalg.api.ops.impl.reduce.bp.CumProdBp;
import org.nd4j.linalg.api.ops.impl.updaters.AdaBeliefUpdater;
import org.nd4j.linalg.api.ops.impl.updaters.AdaDeltaUpdater;
import org.nd4j.linalg.api.ops.impl.updaters.AdaGradUpdater;
import org.nd4j.linalg.api.ops.impl.updaters.AdaMaxUpdater;
import org.nd4j.linalg.api.ops.impl.updaters.AdamUpdater;
import org.nd4j.linalg.api.ops.impl.updaters.AmsGradUpdater;
import org.nd4j.linalg.api.ops.impl.updaters.NadamUpdater;
import org.nd4j.linalg.api.ops.impl.updaters.NesterovsUpdater;
import org.nd4j.linalg.api.ops.impl.updaters.RmsPropUpdater;
import org.nd4j.linalg.api.ops.impl.updaters.SgdUpdater;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.indexing.NDArrayIndex;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/** Strict production qualification of shared family adapters, not static admission coverage. */
@Tag("cpu")
class CpuMlirFamilyAdapterParityTest {
    private static final String MLIR = "MLIR CPU JIT";
    private static final long[] SHAPE = {3, 5};

    static Stream<Arguments> updaters() {
        return Stream.of("sgd", "nesterovs", "adagrad", "rmsprop", "adadelta", "adam", "adabelief",
                "adamax", "nadam", "amsgrad").flatMap(kind ->
                Stream.of(DataType.FLOAT, DataType.DOUBLE, DataType.HALF, DataType.BFLOAT16).flatMap(type ->
                        Stream.of(false, true).map(tensors -> Arguments.of(kind, type, tensors))));
    }

    private static SDVariable coefficient(SameDiff sd, String name, DataType type) {
        return sd.placeHolder(name, type);
    }

    private static String[] updater(SameDiff sd, String kind, DataType type, boolean tensors) {
        SDVariable g = sd.placeHolder("g", type, SHAPE);
        SDVariable a = sd.placeHolder("a", type, SHAPE);
        SDVariable b = sd.placeHolder("b", type, SHAPE);
        SDVariable c = sd.placeHolder("c", type, SHAPE);
        SDVariable lr = tensors ? coefficient(sd, "lr", type) : null;
        SDVariable beta1 = tensors ? coefficient(sd, "beta1", type) : null;
        SDVariable beta2 = tensors ? coefficient(sd, "beta2", type) : null;
        SDVariable epsilon = tensors ? coefficient(sd, "epsilon", type) : null;
        DynamicCustomOp op;
        switch (kind) {
            case "sgd": op = tensors ? new SgdUpdater(sd, g, lr) : new SgdUpdater(sd, g, 0.01); break;
            case "nesterovs": op = tensors ? new NesterovsUpdater(sd, g, a, lr, beta1)
                    : new NesterovsUpdater(sd, g, a, 0.01, 0.9); break;
            case "adagrad": op = tensors ? new AdaGradUpdater(sd, g, a, lr, epsilon)
                    : new AdaGradUpdater(sd, g, a, 0.01, 1e-4); break;
            case "rmsprop": op = tensors ? new RmsPropUpdater(sd, g, a, lr, beta2, epsilon)
                    : new RmsPropUpdater(sd, g, a, 0.01, 0.99, 1e-4); break;
            case "adadelta": op = tensors ? new AdaDeltaUpdater(sd, g, a, b, beta2, epsilon)
                    : new AdaDeltaUpdater(sd, g, a, b, 0.99, 1e-4); break;
            case "adam": op = tensors ? new AdamUpdater(sd, g, a, b, lr, beta1, beta2, epsilon, 3)
                    : new AdamUpdater(sd, g, a, b, 0.01, 0.9, 0.99, 1e-4, 3); break;
            case "adabelief": op = tensors ? new AdaBeliefUpdater(sd, g, a, b, lr, beta1, beta2, epsilon, 3)
                    : new AdaBeliefUpdater(sd, g, a, b, 0.01, 0.9, 0.99, 1e-4, 3); break;
            case "adamax": op = tensors ? new AdaMaxUpdater(sd, g, a, b, lr, beta1, beta2, epsilon, 3)
                    : new AdaMaxUpdater(sd, g, a, b, 0.01, 0.9, 0.99, 1e-4, 3); break;
            case "nadam": op = tensors ? new NadamUpdater(sd, g, a, b, lr, beta1, beta2, epsilon, 3)
                    : new NadamUpdater(sd, g, a, b, 0.01, 0.9, 0.99, 1e-4, 3); break;
            case "amsgrad": op = tensors ? new AmsGradUpdater(sd, g, a, b, c, lr, beta1, beta2, epsilon, 3)
                    : new AmsGradUpdater(sd, g, a, b, c, 0.01, 0.9, 0.99, 1e-4, 3); break;
            default: throw new IllegalArgumentException(kind);
        }
        SDVariable[] outputs = op.outputVariables();
        String[] names = new String[outputs.length];
        for (int i = 0; i < outputs.length; i++) names[i] = outputs[i].rename("out" + i).name();
        return names;
    }

    private static INDArray strided(DataType type, double start) {
        INDArray backing = Nd4j.linspace(start, start + 0.5, 30, type).reshape('c', 3, 10);
        return backing.get(NDArrayIndex.all(), NDArrayIndex.interval(0, 2, 10));
    }

    private static Map<String, INDArray> updaterFeeds(DataType type, boolean tensors, int replay) {
        Map<String, INDArray> feeds = new LinkedHashMap<>();
        feeds.put("g", strided(type, -0.25 + replay * 0.015625));
        feeds.put("a", strided(type, 0.125));
        feeds.put("b", strided(type, 0.0625).dup('f'));
        feeds.put("c", strided(type, 0.25));
        if (tensors) {
            feeds.put("lr", Nd4j.scalar(type, 0.01 + replay * 0.001));
            feeds.put("beta1", Nd4j.scalar(type, 0.9));
            feeds.put("beta2", Nd4j.scalar(type, 0.99));
            feeds.put("epsilon", Nd4j.scalar(type, 1e-4));
        }
        return feeds;
    }

    private static Map<String, INDArray> copied(Map<String, INDArray> values) {
        Map<String, INDArray> result = new LinkedHashMap<>();
        values.forEach((name, value) -> result.put(name, value.dup('c')));
        return result;
    }

    private static Map<String, INDArray> snapshot(Map<String, INDArray> values) {
        return copied(values);
    }

    private static void compare(Map<String, INDArray> expected, Map<String, INDArray> actual,
                                INDArray contractionBound) {
        assertEquals(expected.keySet(), actual.keySet());
        expected.forEach((name, want) -> {
            if (contractionBound != null) {
                MatmulContractionBound.assertWithin(name, want, actual.get(name), contractionBound);
            } else {
                KernelCatalogComparison.assertBitExact(name, want, actual.get(name));
            }
        });
    }

    private static void parity(Function<SameDiff, String[]> graph,
                               Function<Integer, Map<String, INDArray>> inputs) {
        parity(graph, inputs, null);
    }

    private static void parity(Function<SameDiff, String[]> graph,
                               Function<Integer, Map<String, INDArray>> inputs,
                               Function<Map<String, INDArray>, INDArray> contractionBound) {
        assumeTrue(!Nd4j.backends().isCudaAvailable(), "select nd4j-native for CPU-MLIR qualification");
        boolean previous = InferenceSession.isDynamicShapePlanEnabled();
        boolean helpers = Nd4j.getEnvironment().helpersAllowed();
        Nd4j.getEnvironment().allowHelpers(false);
        InferenceSession.setDynamicShapePlanEnabled(true);
        try (SameDiff sd = SameDiff.create()) {
            String[] outputs = graph.apply(sd);
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);
            sd.output(inputs.apply(0), outputs);
            DspHandle handle = sd.dsp();
            DspPlanCompilation.requireCompiled(handle, "CPU shared family warmup");
            handle.setBackendPriority(MLIR);
            assertTrue(handle.availableBackends().contains(MLIR), handle.availableBackends());
            assertTrue(handle.numSegments() > 0);
            for (int s = 0; s < handle.numSegments(); s++) {
                BackendPlanManager.setSegmentBackendOverride(handle.getNativePlanHandle(), s, MLIR);
                handle.invalidateSegmentCache(s);
            }
            for (int replay = 0; replay < 3; replay++) {
                Map<String, INDArray> feeds = inputs.apply(replay);
                Map<String, INDArray> expected;
                InferenceSession.setDynamicShapePlanEnabled(false);
                try (SameDiff reference = SameDiff.create()) {
                    String[] names = graph.apply(reference);
                    expected = snapshot(reference.output(copied(feeds), names));
                } finally {
                    InferenceSession.setDynamicShapePlanEnabled(true);
                }
                Map<String, INDArray> actual = DspPlanCompilation.executeUntilLaneExecuted(handle,
                        () -> snapshot(sd.output(feeds, outputs)), "CPU shared family replay " + replay);
                INDArray bound = contractionBound == null ? null : contractionBound.apply(feeds);
                compare(expected, actual, bound);
                for (int s = 0; s < handle.numSegments(); s++) {
                    assertTrue(handle.segmentCompiledBackend(s).contains(MLIR));
                    String audit = handle.segmentCompilationAudit(s);
                    assertTrue(audit.contains("\"wasCompiled\":true"), audit);
                    assertFalse(audit.contains("\"wasCompiled\":false"), audit);
                }
            }
        } finally {
            Nd4j.getEnvironment().allowHelpers(helpers);
            InferenceSession.setDynamicShapePlanEnabled(previous);
        }
    }

    @ParameterizedTest(name = "{0}/{1}/tensorCoefficients={2}")
    @MethodSource("updaters")
    void allTenUpdaterAdapters(String kind, DataType type, boolean tensors) {
        parity(sd -> updater(sd, kind, type, tensors), replay -> updaterFeeds(type, tensors, replay));
    }

    private static String[] namedOutputs(DynamicCustomOp op, int count) {
        SDVariable[] outputs = op.outputVariables();
        assertEquals(count, outputs.length, "qualify every native result, not only the data result");
        String[] names = new String[count];
        for (int i = 0; i < count; i++) names[i] = outputs[i].rename("out" + i).name();
        return names;
    }

    static Stream<Arguments> derivatives() {
        return Stream.of(false, true).flatMap(product ->
                Stream.of(DataType.FLOAT, DataType.DOUBLE, DataType.HALF, DataType.BFLOAT16).flatMap(type ->
                        Stream.of(false, true).flatMap(exclusive -> Stream.of(false, true).flatMap(reverse ->
                                Stream.of(false, true).flatMap(tensorAxis -> Stream.of(false, true)
                                        .map(zeros -> Arguments.of(product, type, exclusive, reverse, tensorAxis, zeros)))))));
    }

    @ParameterizedTest(name = "product={0}/{1}/exclusive={2}/reverse={3}/axisResult={4}/zeros={5}")
    @MethodSource("derivatives")
    void derivativeScanStagesAndAxisResult(boolean product, DataType type, boolean exclusive,
                                           boolean reverse, boolean tensorAxis, boolean zeros) {
        parity(sd -> {
            SDVariable x = sd.placeHolder("x", type, 3, 5);
            SDVariable gradient = sd.placeHolder("gradient", type, 3, 5);
            DynamicCustomOp op;
            if (tensorAxis) {
                SDVariable axis = sd.constant("axis", Nd4j.createFromArray(1L));
                op = product ? new CumProdBp(sd, x, axis, gradient, false, exclusive, reverse)
                        : new CumSumBp(sd, x, axis, gradient, false, exclusive, reverse);
            } else {
                op = product ? new CumProdBp(sd, x, gradient, exclusive, reverse, 1L)
                        : new CumSumBp(sd, x, gradient, exclusive, reverse, 1L);
            }
            return namedOutputs(op, tensorAxis ? 2 : 1);
        }, replay -> {
            Map<String, INDArray> feeds = new LinkedHashMap<>();
            INDArray x = strided(type, 0.5 + replay * 0.125);
            if (zeros) {
                x.putScalar(0, 1, 0.0);
                x.putScalar(1, 3, -0.0);
            }
            feeds.put("x", x);
            feeds.put("gradient", strided(type, -0.25).dup('f'));
            return feeds;
        });
    }

    static Stream<Arguments> attentionBackward() {
        return Stream.of(DataType.FLOAT, DataType.DOUBLE, DataType.HALF, DataType.BFLOAT16).flatMap(type ->
                Stream.of(false, true).flatMap(scaled -> Stream.of(false, true).flatMap(mask ->
                        Stream.of(false, true).map(fortran -> Arguments.of(type, scaled, mask, fortran)))));
    }

    @ParameterizedTest(name = "attentionBP/{0}/scaled={1}/mask={2}/fortran={3}")
    @MethodSource("attentionBackward")
    void attentionBackwardWorkspaceAllThreeResults(DataType type, boolean scaled, boolean mask, boolean fortran) {
        parity(sd -> {
            SDVariable q = sd.placeHolder("q", type, 1, 2, 3);
            SDVariable k = sd.placeHolder("k", type, 1, 2, 4);
            SDVariable v = sd.placeHolder("v", type, 1, 5, 4);
            SDVariable eps = sd.placeHolder("eps", type, 1, 5, 3);
            SDVariable m = mask ? sd.placeHolder("mask", type, 1, 4) : null;
            return namedOutputs(new DotProductAttentionBp(sd, q, k, v, eps, m, scaled), 3);
        }, replay -> {
            Map<String, INDArray> feeds = new LinkedHashMap<>();
            char order = fortran ? 'f' : 'c';
            feeds.put("q", Nd4j.linspace(-0.25 + replay * 0.125, 0.375, 6, type).reshape('c', 1, 2, 3).dup(order));
            feeds.put("k", Nd4j.linspace(-0.375, 0.5, 8, type).reshape('c', 1, 2, 4).dup(order));
            feeds.put("v", Nd4j.linspace(-0.5, 0.25, 20, type).reshape('c', 1, 5, 4).dup(order));
            feeds.put("eps", Nd4j.linspace(0.125, 0.875 + replay * 0.125, 15, type).reshape('c', 1, 5, 3).dup(order));
            if (mask) feeds.put("mask", Nd4j.createFromArray(1.0, 0.0, 1.0, 1.0).castTo(type).reshape(1, 4));
            return feeds;
        });
    }

    static Stream<Arguments> composites() {
        return Stream.of(false, true).flatMap(norm ->
                Stream.of(DataType.FLOAT, DataType.DOUBLE, DataType.HALF, DataType.BFLOAT16).flatMap(type ->
                        Stream.of(1L, 3L, 33L, 65L).flatMap(k -> Stream.of(false, true)
                                .map(view -> Arguments.of(norm, type, k, view)))));
    }

    @ParameterizedTest(name = "composite/norm={0}/{1}/K={2}/view={3}")
    @MethodSource("composites")
    void compositeContractionUsesDeclaredFoldTopology(boolean norm, DataType type, long k, boolean view) {
        parity(sd -> {
            SDVariable x = sd.placeHolder("x", type, 3, k);
            SDVariable w = sd.placeHolder("w", type, k, 5);
            SDVariable p = norm ? sd.placeHolder("p", type, k) : sd.placeHolder("p", type, k, 5);
            DynamicCustomOp op = norm ? new RmsNormLinear(sd, x, p, w, 1e-6)
                    : new FusedGemmSwiglu(sd, x, w, p);
            return namedOutputs(op, 1);
        }, replay -> {
            Map<String, INDArray> feeds = new LinkedHashMap<>();
            INDArray x = Nd4j.linspace(-0.375 + replay * 0.125, 0.5, 3 * k * (view ? 2 : 1), type)
                    .reshape('c', 3, k * (view ? 2 : 1));
            if (view) x = x.get(NDArrayIndex.all(), NDArrayIndex.interval(0, 2, 2 * k));
            feeds.put("x", x);
            feeds.put("w", Nd4j.linspace(-0.25, 0.375, 5 * k, type).reshape('c', k, 5).dup('f'));
            feeds.put("p", norm ? Nd4j.linspace(0.5, 1.25, k, type).reshape(k)
                    : Nd4j.linspace(-0.5, 0.25, 5 * k, type).reshape('c', k, 5));
            return feeds;
        }, type == DataType.FLOAT && k > 1 ? feeds -> {
            double u = MatmulContractionBound.unitRoundoff(type);
            return norm
                    ? MatmulContractionBound.rmsNormLinearBound(feeds.get("x"), feeds.get("p"), feeds.get("w"), 1e-6, u)
                    : MatmulContractionBound.swigluBound(feeds.get("x"), feeds.get("w"), feeds.get("p"), u, 0.0);
        } : null);
    }

    static Stream<Arguments> carried() {
        return Stream.of("solve", "einsum", "scan", "loss", "sampler", "attention").flatMap(kind ->
                Stream.of(DataType.FLOAT, DataType.DOUBLE, DataType.HALF, DataType.BFLOAT16)
                        .map(type -> Arguments.of(kind, type)));
    }

    @ParameterizedTest(name = "{0}/{1}")
    @MethodSource("carried")
    void carriedScratchAndPositionDomains(String kind, DataType type) {
        parity(sd -> {
            SDVariable x = sd.placeHolder("x", type, 3, 3);
            SDVariable y = sd.placeHolder("y", type, 3, 3);
            SDVariable out;
            if (kind.equals("solve")) out = sd.linalg().triangularSolve(x, y, true, false);
            else if (kind.equals("einsum")) out = sd.linalg().einsum(new SDVariable[]{x, y, x}, "ab,bc,cd->ad");
            else if (kind.equals("loss")) out = sd.loss().meanSquaredError(x, y, sd.constant(Nd4j.scalar(type, 1)));
            else if (kind.equals("sampler")) out = new TokenSample(sd, x, 1.0, 0, 0.0, 42)
                    .withStopTokenSuppression(2, 0, 2).outputVariable();
            else if (kind.equals("attention")) out = new DotProductAttention(sd, x.reshape(1, 3, 3),
                    y.reshape(1, 3, 3), x.reshape(1, 3, 3), null, true, false).outputVariable();
            else out = sd.cumsum(x, true, true, 1L);
            return new String[]{out.rename("out").name()};
        }, replay -> {
            Map<String, INDArray> feeds = new LinkedHashMap<>();
            feeds.put("x", Nd4j.createFromArray(new double[][]{{2, 0, 0}, {1, 3, 0}, {-1, 2, 4}})
                    .castTo(type).dup('f'));
            feeds.put("y", Nd4j.linspace(0.125 + replay, 1.125 + replay, 9, type).reshape('c', 3, 3));
            return feeds;
        });
    }
}
