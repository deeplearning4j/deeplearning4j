/*
 * SPDX-License-Identifier: Apache-2.0
 * This program and the accompanying materials are made available under the
 * terms of the Apache License, Version 2.0.
 */
package org.eclipse.deeplearning4j.nd4j.linalg.ops;

import lombok.extern.slf4j.Slf4j;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.common.tests.tags.NativeTag;
import org.nd4j.linalg.BaseNd4jTestWithBackends;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.autodiff.samediff.execution.DynamicShapeSlot;
import org.nd4j.linalg.api.ops.OpContext;
import org.nd4j.linalg.api.ops.TransformOp;
import org.nd4j.linalg.api.ops.executioner.LegacyOpExecution;
import org.nd4j.linalg.api.ops.executioner.OpExecutioner;
import org.nd4j.linalg.api.ops.impl.indexaccum.IndexMax;
import org.nd4j.linalg.api.ops.impl.reduce3.EuclideanDistance;
import org.nd4j.linalg.api.ops.impl.scalar.ScalarAdd;
import org.nd4j.linalg.api.ops.impl.summarystats.Variance;
import org.nd4j.linalg.api.ops.impl.transforms.same.Abs;
import org.nd4j.linalg.api.ops.impl.transforms.same.Floor;
import org.nd4j.linalg.api.ops.impl.transforms.same.Sign;
import org.nd4j.linalg.api.ops.random.impl.DropOut;
import org.nd4j.linalg.api.ops.random.impl.GaussianDistribution;
import org.nd4j.linalg.api.rng.Random;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.factory.Nd4jBackend;
import org.nd4j.nativeblas.NativeOps;
import org.nd4j.nativeblas.OpaqueNDArray;

import java.util.Arrays;
import java.util.HashSet;
import java.util.Set;
import java.util.function.BiFunction;
import java.util.function.DoubleUnaryOperator;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * ADR-0203 section 7: every eager legacy op reaches native through {@code execLegacyOp}, the family's legacy
 * wrapper run by DeclarableOp::execute. These witnesses pin the layouts the wrappers read (axes in iArgs, keepDims and
 * all-pairs in bArgs, the summary-stats bias flag in iArgs[0], the random generator bound to the call) and the FP8
 * admission the legacy JNI entries bypassed. Every expectation is computed independently in double precision.
 *
 * <p>Run on each backend:
 * <pre>
 * cd platform-tests &amp;&amp; mvn test -Dbackend.artifactId=nd4j-native -Dtest=LegacyOpExecutionRoutingTest \
 *     2&gt;&amp;1 | tee /tmp/legacy-exec-routing-cpu.log
 * cd platform-tests &amp;&amp; mvn test -Dbackend.artifactId=nd4j-cuda-12.9 -Dtest=LegacyOpExecutionRoutingTest \
 *     2&gt;&amp;1 | tee /tmp/legacy-exec-routing-cuda.log
 * </pre>
 * The microbenchmark is opt-in: add {@code -Dtest=LegacyOpExecutionRoutingTest#eagerLegacyLoopMicrobenchmark*
 * -Dnd4j.legacyExec.microbench=true} and run it once on the tree before the routing and once after.
 */
@Slf4j
@NativeTag
public class LegacyOpExecutionRoutingTest extends BaseNd4jTestWithBackends {

    private static final DataType[] FP8 = {DataType.FLOAT8, DataType.FLOAT8_E5M2};

    /** Exact in both FP8 encodings, and so are their abs, floor and sign. */
    private static final float[] FP8_EXACT = {-2.5f, -1f, -0.5f, 0f, 0.5f, 1.5f, 3f, 4f};

    @Override
    public char ordering() {
        return 'c';
    }

    @ParameterizedTest
    @MethodSource("configs")
    public void legacyTransformAdmitsFp8(Nd4jBackend backend) {
        for (DataType type : FP8) {
            assertFp8Transform(type, "abs", Abs::new, Math::abs);
            assertFp8Transform(type, "floor", Floor::new, Math::floor);
            assertFp8Transform(type, "sign", Sign::new, Math::signum);
        }
    }

    private static void assertFp8Transform(DataType type, String name,
                                           BiFunction<INDArray, INDArray, TransformOp> factory,
                                           DoubleUnaryOperator reference) {
        INDArray x = Nd4j.createFromArray(FP8_EXACT).castTo(type);
        INDArray z = Nd4j.create(type, FP8_EXACT.length);
        Nd4j.getExecutioner().exec(factory.apply(x, z));
        assertEquals(type, z.dataType(), name + " keeps x's type");
        float[] expected = new float[FP8_EXACT.length];
        for (int i = 0; i < expected.length; i++) {
            expected[i] = (float) reference.applyAsDouble(FP8_EXACT[i]);
        }
        assertArrayEquals(expected, z.castTo(DataType.FLOAT).toFloatVector(), 0f, name + " at " + type);
        assertArrayEquals(FP8_EXACT, x.castTo(DataType.FLOAT).toFloatVector(), 0f, name + " leaves x untouched");
    }

    /** All pairs: z[i][j] compares x's row i with y's row j (the reduce3 wrapper's bArgs[1]). */
    @ParameterizedTest
    @MethodSource("configs")
    public void reduce3AllPairs(Nd4jBackend backend) {
        INDArray x = ramp(3, 5, 0.25);
        INDArray y = ramp(4, 5, -0.5);
        EuclideanDistance op = new EuclideanDistance(x, y, true, 1);
        Nd4j.getExecutioner().exec(op);
        INDArray z = op.z();
        assertArrayEquals(new long[]{3, 4}, z.shape());
        double[][] xs = x.toDoubleMatrix();
        double[][] ys = y.toDoubleMatrix();
        for (int i = 0; i < 3; i++) {
            for (int j = 0; j < 4; j++) {
                assertEquals(euclidean(xs[i], ys[j]), z.getDouble(i, j), 1e-4, "pair (" + i + ", " + j + ")");
            }
        }
    }

    /** Broadcast: each x TAD against the whole of a rank-one y. */
    @ParameterizedTest
    @MethodSource("configs")
    public void reduce3EachTadAgainstWholeY(Nd4jBackend backend) {
        INDArray x = ramp(3, 5, 0.25);
        INDArray y = ramp(1, 5, -0.5).reshape(5);
        EuclideanDistance op = new EuclideanDistance(x, y, 1);
        Nd4j.getExecutioner().exec(op);
        INDArray z = op.z();
        assertEquals(3, z.length());
        double[][] xs = x.toDoubleMatrix();
        double[] ys = y.toDoubleVector();
        for (int i = 0; i < 3; i++) {
            assertEquals(euclidean(xs[i], ys), z.getDouble(i), 1e-4, "row " + i);
        }
    }

    /** Pairwise TADs: row i of x against row i of y, and the whole-array distance for a scalar z. */
    @ParameterizedTest
    @MethodSource("configs")
    public void reduce3PairwiseTadsAndWholeArray(Nd4jBackend backend) {
        INDArray x = ramp(3, 5, 0.25);
        INDArray y = ramp(3, 5, -0.5);
        EuclideanDistance op = new EuclideanDistance(x, y, 1);
        Nd4j.getExecutioner().exec(op);
        double[][] xs = x.toDoubleMatrix();
        double[][] ys = y.toDoubleMatrix();
        double squares = 0;
        for (int i = 0; i < 3; i++) {
            double row = euclidean(xs[i], ys[i]);
            assertEquals(row, op.z().getDouble(i), 1e-4, "row " + i);
            squares += row * row;
        }
        EuclideanDistance whole = new EuclideanDistance(x, y, new long[0]);
        Nd4j.getExecutioner().exec(whole);
        assertEquals(Math.sqrt(squares), whole.z().getDouble(0), 1e-4);
    }

    /** Summary stats: the bias flag travels in iArgs[0] ahead of the axes. */
    @ParameterizedTest
    @MethodSource("configs")
    public void varianceAlongAxisAndWholeArray(Nd4jBackend backend) {
        INDArray x = ramp(3, 5, 0.25);
        double[][] xs = x.toDoubleMatrix();
        for (boolean biasCorrected : new boolean[]{true, false}) {
            Variance rows = new Variance(x, biasCorrected, new long[]{1});
            Nd4j.getExecutioner().exec(rows);
            for (int i = 0; i < 3; i++) {
                assertEquals(variance(xs[i], biasCorrected), rows.z().getDouble(i), 1e-4,
                        "row " + i + " biasCorrected=" + biasCorrected);
            }
            Variance whole = new Variance(x, biasCorrected, new long[0]);
            Nd4j.getExecutioner().exec(whole);
            assertEquals(variance(x.reshape(15).toDoubleVector(), biasCorrected), whole.z().getDouble(0), 1e-4,
                    "whole array biasCorrected=" + biasCorrected);
        }
    }

    /** Index reduce: axes (a negative one included) in iArgs, keepDims in bArgs, a scalar z over the whole array. */
    @ParameterizedTest
    @MethodSource("configs")
    public void indexMaxAxesKeepDimsAndWholeArray(Nd4jBackend backend) {
        INDArray x = Nd4j.createFromArray(new float[][]{{1, 7, 3, 2}, {9, 0, 4, 8}, {5, 6, 11, 10}});
        long[] rowMax = {1, 0, 2};

        IndexMax kept = new IndexMax(x, true, 1);
        Nd4j.getExecutioner().exec(kept);
        assertArrayEquals(new long[]{3, 1}, kept.z().shape());
        assertArrayEquals(rowMax, kept.z().reshape(3).toLongVector());

        IndexMax negative = new IndexMax(x, -1);
        Nd4j.getExecutioner().exec(negative);
        assertArrayEquals(rowMax, negative.z().reshape(3).toLongVector());

        IndexMax columns = new IndexMax(x, 0);
        Nd4j.getExecutioner().exec(columns);
        assertArrayEquals(new long[]{1, 0, 2, 2}, columns.z().reshape(4).toLongVector());

        IndexMax whole = new IndexMax(x, new long[0]);
        Nd4j.getExecutioner().exec(whole);
        assertEquals(10L, whole.z().getLong(0));
    }

    /** A zero-input random op draws from the generator bound to the call and advances it in place. */
    @ParameterizedTest
    @MethodSource("configs")
    public void gaussianIsSeededAndAdvancesTheGenerator(Nd4jBackend backend) {
        Random rng = Nd4j.getRandom();
        rng.setSeed(119);
        INDArray first = gaussian(rng);
        INDArray second = gaussian(rng);
        rng.setSeed(119);
        INDArray repeated = gaussian(rng);

        assertEquals(first, repeated, "the same seed draws the same values");
        assertFalse(first.equals(second), "a second draw continues from the advanced state");
        double mean = first.meanNumber().doubleValue();
        assertTrue(Math.abs(mean) < 0.5, "N(0, 1) sample mean " + mean);
    }

    /** A random op with an x input (execRandom2's operands) is seeded the same way. */
    @ParameterizedTest
    @MethodSource("configs")
    public void dropOutIsSeeded(Nd4jBackend backend) {
        Random rng = Nd4j.getRandom();
        INDArray x = Nd4j.valueArrayOf(new long[]{256}, 2.0f, DataType.FLOAT);
        rng.setSeed(7);
        INDArray first = Nd4j.create(DataType.FLOAT, 256);
        Nd4j.getExecutioner().exec(new DropOut(x, first, 0.5), rng);
        rng.setSeed(7);
        INDArray repeated = Nd4j.create(DataType.FLOAT, 256);
        Nd4j.getExecutioner().exec(new DropOut(x, repeated, 0.5), rng);

        assertEquals(first, repeated, "the same seed drops the same elements");
        Set<Float> values = new HashSet<>();
        for (float v : first.toFloatVector()) {
            values.add(v);
        }
        assertTrue(values.contains(0f), "some elements dropped: " + values);
        assertEquals(2, values.size(), "kept elements share one value: " + values);
        assertArrayEquals(new float[256], x.sub(2.0f).toFloatVector(), 0f, "x is untouched");
    }

    /**
     * Eager-loop cost per call for each routed family. Opt-in (-Dnd4j.legacyExec.microbench=true); run it on the
     * tree before the routing and after, on each backend, and compare the logged ns/op.
     */
    @ParameterizedTest
    @MethodSource("configs")
    public void eagerLegacyLoopMicrobenchmark(Nd4jBackend backend) {
        assumeTrue(Boolean.getBoolean("nd4j.legacyExec.microbench"), "opt-in microbenchmark");
        int warmup = 2_000;
        int iterations = 20_000;
        INDArray vector = ramp(1, 64, 0.25).reshape(64);
        INDArray vectorOut = Nd4j.create(DataType.FLOAT, 64);
        INDArray matrix = ramp(16, 64, 0.25);

        Runnable transform = () -> Nd4j.getExecutioner().exec(new Abs(vector, vectorOut));
        Runnable scalar = () -> Nd4j.getExecutioner().exec(new ScalarAdd(vector, null, vectorOut, 1.0));
        Runnable reduce = () -> Nd4j.getExecutioner().exec(new Variance(matrix, true, new long[]{1}));
        Runnable indexReduce = () -> Nd4j.getExecutioner().exec(new IndexMax(matrix, 1));

        log.info("LEGACY_EXEC_MICROBENCH backend={} transform_ns_per_op={} scalar_ns_per_op={}"
                        + " variance_ns_per_op={} indexmax_ns_per_op={}",
                backend.getClass().getSimpleName(),
                nanosPerCall(transform, warmup, iterations), nanosPerCall(scalar, warmup, iterations),
                nanosPerCall(reduce, warmup, iterations), nanosPerCall(indexReduce, warmup, iterations));
    }

    /**
     * Where the routed path's per-op cost goes, by elimination. Opt-in like the microbenchmark. Sibling of
     * {@link #eagerLegacyCostAttribution}, which measured (CPU, Abs on 64 floats): full 55.5us, legacy_jni 52.9us,
     * native_exec 45.4us, context_churn 1.26us. native_exec + churn = 46.7us, so ~8.8us of full is neither native
     * execution nor context lifecycle. This times that remainder's candidates so the one that carries it is measured,
     * not argued. Each row is a timing with no assertion.
     *
     * <p>Read the rows against that baseline: error_pair near the remainder means the per-op error-state transitions
     * carry it; error_pair near zero means the cost sits inside native's execLegacyOp wrapper path, which no Java row
     * can see, and the next probe is a native one.
     */
    @ParameterizedTest
    @MethodSource("configs")
    public void eagerLegacyRemainderComponents(Nd4jBackend backend) throws Exception {
        assumeTrue(Boolean.getBoolean("nd4j.legacyExec.microbench"), "opt-in microbenchmark");
        int warmup = 2_000;
        int iterations = 20_000;
        INDArray vector = ramp(1, 64, 0.25).reshape(64);
        INDArray vectorOut = Nd4j.create(DataType.FLOAT, 64);
        NativeOps nativeOps = Nd4j.getNativeOps();
        int absOpNum = new Abs(vector, vectorOut).opNum();

        Runnable errorPair = () -> {
            nativeOps.clearLastError();
            nativeOps.lastErrorCode();
        };
        Runnable opAlloc = () -> {
            Abs op = new Abs(vector, vectorOut);
            if (op == null) throw new IllegalStateException("unreachable");
        };

        long errorPairNanos;
        long opAllocNanos;
        long nativeExecWithPairNanos;
        try (OpContext context = Nd4j.getExecutioner().buildContext()) {
            context.shapeFunctionOverride(true);
            context.setInputArrays(vector);
            context.setOutputArrays(vectorOut);
            errorPairNanos = nanosPerCall(errorPair, warmup, iterations);
            opAllocNanos = nanosPerCall(opAlloc, warmup, iterations);
            Runnable nativeExecWithPair = () -> {
                nativeOps.clearLastError();
                nativeOps.execLegacyOp(null, DynamicShapeSlot.LEGACY_TRANSFORM_SAME, absOpNum,
                        context.contextPointer(), null);
                nativeOps.lastErrorCode();
            };
            nativeExecWithPairNanos = nanosPerCall(nativeExecWithPair, warmup, iterations);
            assertEquals(0, nativeOps.lastErrorCode(), "execLegacyOp transform");
        }

        log.info("LEGACY_EXEC_REMAINDER backend={} error_pair_ns={} op_alloc_ns={} native_exec_with_pair_ns={}",
                backend.getClass().getSimpleName(), errorPairNanos, opAllocNanos, nativeExecWithPairNanos);
    }

    /**
     * Splits one routed transform's cost (Abs on 64 floats) into its parts. Opt-in like the microbenchmark:
     * <ul>
     *   <li>full: the routed call (LegacyOpExecution through the executioner)</li>
     *   <li>legacy_jni: the pre-routing call, OpaqueNDArray wrappers plus execTransformSame</li>
     *   <li>native_exec: execLegacyOp alone on one context built once (wrapper lookup plus DeclarableOp::execute)</li>
     *   <li>context_churn: building, filling and closing the context, without executing</li>
     * </ul>
     */
    @ParameterizedTest
    @MethodSource("configs")
    public void eagerLegacyCostAttribution(Nd4jBackend backend) throws Exception {
        assumeTrue(Boolean.getBoolean("nd4j.legacyExec.microbench"), "opt-in microbenchmark");
        int warmup = 2_000;
        int iterations = 20_000;
        INDArray vector = ramp(1, 64, 0.25).reshape(64);
        INDArray vectorOut = Nd4j.create(DataType.FLOAT, 64);
        NativeOps nativeOps = Nd4j.getNativeOps();
        int absOpNum = new Abs(vector, vectorOut).opNum();

        Runnable full = () -> Nd4j.getExecutioner().exec(new Abs(vector, vectorOut));
        Runnable legacyJni = () -> nativeOps.execTransformSame(null, absOpNum, OpaqueNDArray.fromINDArray(vector),
                null, OpaqueNDArray.fromINDArray(vectorOut));
        Runnable contextChurn = () -> {
            try (OpContext context = Nd4j.getExecutioner().buildContext()) {
                context.shapeFunctionOverride(true);
                context.setInputArrays(vector);
                context.setOutputArrays(vectorOut);
            } catch (Exception e) {
                throw new IllegalStateException(e);
            }
        };

        long fullNanos = nanosPerCall(full, warmup, iterations);
        long legacyJniNanos = nanosPerCall(legacyJni, warmup, iterations);
        assertEquals(0, nativeOps.lastErrorCode(), "legacy JNI transform");
        long nativeExecNanos;
        try (OpContext context = Nd4j.getExecutioner().buildContext()) {
            context.shapeFunctionOverride(true);
            context.setInputArrays(vector);
            context.setOutputArrays(vectorOut);
            Runnable nativeExec = () -> nativeOps.execLegacyOp(null, DynamicShapeSlot.LEGACY_TRANSFORM_SAME, absOpNum,
                    context.contextPointer(), null);
            nativeExecNanos = nanosPerCall(nativeExec, warmup, iterations);
            assertEquals(0, nativeOps.lastErrorCode(), "execLegacyOp transform");
        }
        long contextChurnNanos = nanosPerCall(contextChurn, warmup, iterations);

        log.info("LEGACY_EXEC_ATTRIBUTION backend={} full_ns={} legacy_jni_ns={} native_exec_ns={} context_churn_ns={}",
                backend.getClass().getSimpleName(), fullNanos, legacyJniNanos, nativeExecNanos, contextChurnNanos);
    }

    /**
     * Drift-cancelled comparison of the three arms on Abs on 64 floats. Opt-in like the microbenchmark. Same jar, same
     * process, same op: the arms run in short alternating blocks, each round every arm in a rotated order, so no arm is
     * systematically first or last. Each difference is paired per round and reported with its median and p10/p90.
     *
     * <p>Read the spread, not just the median: a difference whose p10..p90 interval does not straddle zero is a real
     * effect; one that straddles zero is not resolved by this run. Per-arm rows are the raw median ns/op.
     */
    @ParameterizedTest
    @MethodSource("configs")
    public void eagerLegacyPairedInterleaved(Nd4jBackend backend) throws Exception {
        assumeTrue(Boolean.getBoolean("nd4j.legacyExec.microbench"), "opt-in microbenchmark");
        int warmup = 2_000;
        int callsPerBlock = 500;
        int rounds = 60;
        INDArray vector = ramp(1, 64, 0.25).reshape(64);
        INDArray vectorOut = Nd4j.create(DataType.FLOAT, 64);
        NativeOps nativeOps = Nd4j.getNativeOps();
        int absOpNum = new Abs(vector, vectorOut).opNum();

        Runnable full = () -> Nd4j.getExecutioner().exec(new Abs(vector, vectorOut));
        Runnable legacyJni = () -> nativeOps.execTransformSame(null, absOpNum, OpaqueNDArray.fromINDArray(vector),
                null, OpaqueNDArray.fromINDArray(vectorOut));

        long[] fullPerRound = new long[rounds];
        long[] legacyPerRound = new long[rounds];
        long[] nativePerRound = new long[rounds];

        // Warm every arm before the first round, so round 0 is not billed for class loading. The native arm needs a
        // context while it warms; the measured rounds below open a fresh one.
        try (OpContext warmContext = Nd4j.getExecutioner().buildContext()) {
            warmContext.shapeFunctionOverride(true);
            warmContext.setInputArrays(vector);
            warmContext.setOutputArrays(vectorOut);
            Runnable warmNativeExec = () -> nativeOps.execLegacyOp(null, DynamicShapeSlot.LEGACY_TRANSFORM_SAME, absOpNum,
                    warmContext.contextPointer(), null);
            for (int i = 0; i < warmup; i++) {
                full.run();
                legacyJni.run();
                warmNativeExec.run();
            }
        }
        Nd4j.getExecutioner().commit();

        try (OpContext context = Nd4j.getExecutioner().buildContext()) {
            context.shapeFunctionOverride(true);
            context.setInputArrays(vector);
            context.setOutputArrays(vectorOut);
            Runnable nativeExec = () -> nativeOps.execLegacyOp(null, DynamicShapeSlot.LEGACY_TRANSFORM_SAME, absOpNum,
                    context.contextPointer(), null);

            for (int round = 0; round < rounds; round++) {
                // Rotating start arm: round r starts with arm r % 3, so no arm is always measured first.
                int start = round % 3;
                for (int slot = 0; slot < 3; slot++) {
                    int arm = (start + slot) % 3;
                    Runnable call = arm == 0 ? full : arm == 1 ? legacyJni : nativeExec;
                    long[] into = arm == 0 ? fullPerRound : arm == 1 ? legacyPerRound : nativePerRound;
                    into[round] = nanosPerCall(call, 0, callsPerBlock);
                    Nd4j.getExecutioner().commit();
                }
            }
            assertEquals(0, nativeOps.lastErrorCode(), "execLegacyOp transform");
        }

        log.info("LEGACY_EXEC_PAIRED backend={} rounds={} calls_per_block={}"
                        + " full_median_ns={} legacy_jni_median_ns={} native_exec_median_ns={}"
                        + " full_minus_legacy_jni_ns={} full_minus_native_exec_ns={} native_exec_minus_legacy_jni_ns={}",
                backend.getClass().getSimpleName(), rounds, callsPerBlock,
                median(fullPerRound), median(legacyPerRound), median(nativePerRound),
                stats(diff(fullPerRound, legacyPerRound)), stats(diff(fullPerRound, nativePerRound)),
                stats(diff(nativePerRound, legacyPerRound)));
    }

    /**
     * Test-only 3-arm split isolating where the ~9.6 us {@code full - native_exec} gap lives:
     * {@code full} ({@code executioner.exec(new Abs(...))}) vs {@code legacy_run}
     * ({@code LegacyOpExecution.transform(...)}) vs {@code native_exec} (reused {@code OpContext}
     * {@code nativeOps.execLegacyOp(...)}). Opt-in via {@code -Dnd4j.legacyExec.microbench=true}.
     */
    @ParameterizedTest
    @MethodSource("configs")
    public void eagerLegacyExecutionerSplit(Nd4jBackend backend) throws Exception {
        assumeTrue(Boolean.getBoolean("nd4j.legacyExec.microbench"), "opt-in microbenchmark");
        int warmup = 2_000;
        int callsPerBlock = 500;
        int rounds = 60;
        INDArray vector = ramp(1, 64, 0.25).reshape(64);
        INDArray vectorOut = Nd4j.create(DataType.FLOAT, 64);
        OpExecutioner executioner = Nd4j.getExecutioner();
        NativeOps nativeOps = Nd4j.getNativeOps();
        Abs absOp = new Abs(vector, vectorOut);
        int absOpNum = absOp.opNum();

        Runnable full = () -> Nd4j.getExecutioner().exec(new Abs(vector, vectorOut));
        Runnable legacyRun = () -> LegacyOpExecution.transform(executioner, nativeOps, absOp,
                DynamicShapeSlot.LEGACY_TRANSFORM_SAME, vector, vectorOut);

        long[] fullPerRound = new long[rounds];
        long[] legacyRunPerRound = new long[rounds];
        long[] nativePerRound = new long[rounds];

        try (OpContext warmContext = executioner.buildContext()) {
            warmContext.shapeFunctionOverride(true);
            warmContext.setInputArrays(vector);
            warmContext.setOutputArrays(vectorOut);
            Runnable warmNativeExec = () -> nativeOps.execLegacyOp(null, DynamicShapeSlot.LEGACY_TRANSFORM_SAME,
                    absOpNum, warmContext.contextPointer(), null);
            for (int i = 0; i < warmup; i++) {
                full.run();
                legacyRun.run();
                warmNativeExec.run();
            }
        }
        executioner.commit();

        try (OpContext context = executioner.buildContext()) {
            context.shapeFunctionOverride(true);
            context.setInputArrays(vector);
            context.setOutputArrays(vectorOut);
            Runnable nativeExec = () -> nativeOps.execLegacyOp(null, DynamicShapeSlot.LEGACY_TRANSFORM_SAME,
                    absOpNum, context.contextPointer(), null);

            for (int round = 0; round < rounds; round++) {
                int start = round % 3;
                for (int slot = 0; slot < 3; slot++) {
                    int arm = (start + slot) % 3;
                    Runnable call = arm == 0 ? full : arm == 1 ? legacyRun : nativeExec;
                    long[] into = arm == 0 ? fullPerRound : arm == 1 ? legacyRunPerRound : nativePerRound;
                    into[round] = nanosPerCall(call, 0, callsPerBlock);
                    executioner.commit();
                }
            }
            assertEquals(0, nativeOps.lastErrorCode(), "execLegacyOp transform");
        }

        log.info("LEGACY_EXEC_SPLIT backend={} rounds={} calls_per_block={}"
                        + " full_median_ns={} legacy_run_median_ns={} native_exec_median_ns={}"
                        + " full_minus_legacy_run_ns={} legacy_run_minus_native_exec_ns={} full_minus_native_exec_ns={}",
                backend.getClass().getSimpleName(), rounds, callsPerBlock,
                median(fullPerRound), median(legacyRunPerRound), median(nativePerRound),
                stats(diff(fullPerRound, legacyRunPerRound)), stats(diff(legacyRunPerRound, nativePerRound)),
                stats(diff(fullPerRound, nativePerRound)));
    }

    /**
     * Test-only 3-arm sub-split isolating the +7.8 us {@code legacy_run - native_exec} gap inside
     * {@code LegacyOpExecution.run}: {@code legacy_run} (fresh {@code OpContext} build/close) vs
     * {@code reused_set_exec} (pre-built {@code OpContext} rebinding inputs/outputs + {@code purgeForReuse()})
     * vs {@code native_exec} (pre-bound {@code OpContext}). Opt-in via {@code -Dnd4j.legacyExec.microbench=true}.
     */
    @ParameterizedTest
    @MethodSource("configs")
    public void eagerLegacyRunSubSplit(Nd4jBackend backend) throws Exception {
        assumeTrue(Boolean.getBoolean("nd4j.legacyExec.microbench"), "opt-in microbenchmark");
        int warmup = 2_000;
        int callsPerBlock = 500;
        int rounds = 60;
        INDArray vector = ramp(1, 64, 0.25).reshape(64);
        INDArray vectorOut = Nd4j.create(DataType.FLOAT, 64);
        OpExecutioner executioner = Nd4j.getExecutioner();
        NativeOps nativeOps = Nd4j.getNativeOps();
        Abs absOp = new Abs(vector, vectorOut);
        int absOpNum = absOp.opNum();

        Runnable legacyRun = () -> LegacyOpExecution.transform(executioner, nativeOps, absOp,
                DynamicShapeSlot.LEGACY_TRANSFORM_SAME, vector, vectorOut);

        long[] legacyRunPerRound = new long[rounds];
        long[] reusedSetPerRound = new long[rounds];
        long[] nativePerRound = new long[rounds];

        try (OpContext warmReused = executioner.buildContext();
             OpContext warmNative = executioner.buildContext()) {
            warmNative.shapeFunctionOverride(true);
            warmNative.setInputArrays(vector);
            warmNative.setOutputArrays(vectorOut);
            Runnable warmReusedSet = () -> {
                warmReused.shapeFunctionOverride(true);
                warmReused.setInputArrays(vector);
                warmReused.setOutputArrays(vectorOut);
                int status = nativeOps.execLegacyOp(null, DynamicShapeSlot.LEGACY_TRANSFORM_SAME,
                        absOpNum, warmReused.contextPointer(), null);
                if (nativeOps.lastErrorCode() != 0 || status != 0) {
                    throw new IllegalStateException("execLegacyOp transform failed");
                }
                warmReused.purgeForReuse();
            };
            Runnable warmNativeExec = () -> nativeOps.execLegacyOp(null, DynamicShapeSlot.LEGACY_TRANSFORM_SAME,
                    absOpNum, warmNative.contextPointer(), null);
            for (int i = 0; i < warmup; i++) {
                legacyRun.run();
                warmReusedSet.run();
                warmNativeExec.run();
            }
        }
        executioner.commit();

        try (OpContext reusedContext = executioner.buildContext();
             OpContext nativeContext = executioner.buildContext()) {
            nativeContext.shapeFunctionOverride(true);
            nativeContext.setInputArrays(vector);
            nativeContext.setOutputArrays(vectorOut);
            Runnable reusedSetExec = () -> {
                reusedContext.shapeFunctionOverride(true);
                reusedContext.setInputArrays(vector);
                reusedContext.setOutputArrays(vectorOut);
                int status = nativeOps.execLegacyOp(null, DynamicShapeSlot.LEGACY_TRANSFORM_SAME,
                        absOpNum, reusedContext.contextPointer(), null);
                if (nativeOps.lastErrorCode() != 0 || status != 0) {
                    throw new IllegalStateException("execLegacyOp transform failed");
                }
                reusedContext.purgeForReuse();
            };
            Runnable nativeExec = () -> nativeOps.execLegacyOp(null, DynamicShapeSlot.LEGACY_TRANSFORM_SAME,
                    absOpNum, nativeContext.contextPointer(), null);

            for (int round = 0; round < rounds; round++) {
                int start = round % 3;
                for (int slot = 0; slot < 3; slot++) {
                    int arm = (start + slot) % 3;
                    Runnable call = arm == 0 ? legacyRun : arm == 1 ? reusedSetExec : nativeExec;
                    long[] into = arm == 0 ? legacyRunPerRound : arm == 1 ? reusedSetPerRound : nativePerRound;
                    into[round] = nanosPerCall(call, 0, callsPerBlock);
                    executioner.commit();
                }
            }
            assertEquals(0, nativeOps.lastErrorCode(), "execLegacyOp transform");
        }

        log.info("LEGACY_EXEC_RUN_SUBSPLIT backend={} rounds={} calls_per_block={}"
                        + " legacy_run_median_ns={} reused_set_exec_median_ns={} native_exec_median_ns={}"
                        + " legacy_run_minus_reused_set_exec_ns={} reused_set_exec_minus_native_exec_ns={} legacy_run_minus_native_exec_ns={}",
                backend.getClass().getSimpleName(), rounds, callsPerBlock,
                median(legacyRunPerRound), median(reusedSetPerRound), median(nativePerRound),
                stats(diff(legacyRunPerRound, reusedSetPerRound)), stats(diff(reusedSetPerRound, nativePerRound)),
                stats(diff(legacyRunPerRound, nativePerRound)));
    }

    private static long[] diff(long[] a, long[] b) {
        long[] out = new long[a.length];
        for (int i = 0; i < a.length; i++) {
            out[i] = a[i] - b[i];
        }
        return out;
    }

    /** median,p10,p90 of the values, so a caller reads one string and not three numbers. */
    private static String stats(long[] values) {
        long[] sorted = values.clone();
        Arrays.sort(sorted);
        int mid = sorted.length / 2;
        long median = (sorted.length & 1) == 1 ? sorted[mid] : (sorted[mid - 1] + sorted[mid]) / 2;
        long p10 = sorted[(int) (sorted.length * 0.10)];
        long p90 = sorted[(int) (sorted.length * 0.90)];
        return "median=" + median + ",p10=" + p10 + ",p90=" + p90;
    }

    private static long median(long[] values) {
        long[] sorted = values.clone();
        Arrays.sort(sorted);
        int mid = sorted.length / 2;
        return (sorted.length & 1) == 1 ? sorted[mid] : (sorted[mid - 1] + sorted[mid]) / 2;
    }

    private static long nanosPerCall(Runnable call, int warmup, int iterations) {
        for (int i = 0; i < warmup; i++) {
            call.run();
        }
        Nd4j.getExecutioner().commit();
        long start = System.nanoTime();
        for (int i = 0; i < iterations; i++) {
            call.run();
        }
        // commit() waits for queued device work, so it is inside the measured interval.
        Nd4j.getExecutioner().commit();
        return (System.nanoTime() - start) / iterations;
    }

    private static INDArray gaussian(Random rng) {
        INDArray z = Nd4j.create(DataType.FLOAT, 512);
        Nd4j.getExecutioner().exec(new GaussianDistribution(z, 0.0, 1.0), rng);
        return z;
    }

    /** rows x columns of (r * columns + c) * step - 1, distinct and exact in FLOAT. */
    private static INDArray ramp(int rows, int columns, double step) {
        float[][] values = new float[rows][columns];
        for (int r = 0; r < rows; r++) {
            for (int c = 0; c < columns; c++) {
                values[r][c] = (float) ((r * columns + c) * step - 1);
            }
        }
        return Nd4j.createFromArray(values);
    }

    private static double euclidean(double[] a, double[] b) {
        double sum = 0;
        for (int i = 0; i < a.length; i++) {
            double d = a[i] - b[i];
            sum += d * d;
        }
        return Math.sqrt(sum);
    }

    private static double variance(double[] values, boolean biasCorrected) {
        double mean = 0;
        for (double v : values) {
            mean += v;
        }
        mean /= values.length;
        double squares = 0;
        for (double v : values) {
            squares += (v - mean) * (v - mean);
        }
        return squares / (biasCorrected ? values.length - 1 : values.length);
    }
}
