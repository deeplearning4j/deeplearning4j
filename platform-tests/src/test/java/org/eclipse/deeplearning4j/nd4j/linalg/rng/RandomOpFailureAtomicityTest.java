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
package org.eclipse.deeplearning4j.nd4j.linalg.rng;

import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.function.Executable;
import org.junit.jupiter.api.parallel.Execution;
import org.junit.jupiter.api.parallel.ExecutionMode;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.common.tests.tags.NativeTag;
import org.nd4j.common.tests.tags.TagNames;
import org.nd4j.linalg.BaseNd4jTestWithBackends;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.api.ops.executioner.OpExecutioner;
import org.nd4j.linalg.api.ops.impl.transforms.custom.FusedBiasDropoutResidual;
import org.nd4j.linalg.api.ops.random.impl.BernoulliDistribution;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.factory.Nd4jBackend;

import java.util.Collections;
import java.util.function.Function;
import java.util.function.Supplier;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNotEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

/**
 * Gates the random-state failure-atomicity contract that every random op implicitly promises the shared,
 * thread-bound {@code Nd4j.getRandom()} generator (Philox4x32-10 root/node state; see
 * {@code libnd4j/include/graph/RandomGenerator.h} and, for CUDA, the device-resident coherence layer in
 * {@code libnd4j/include/legacy/cuda/NativeOpExecutioner_random.cu}):
 *
 * <p><b>Contract (A) - no silent re-seed.</b> A random op that throws must leave the generator exactly where it
 * was: the next successful draw must equal what it would have drawn had the failing call never happened. This is
 * checked behaviorally - by comparing a "probe" draw taken right after the failure against the same probe taken
 * from the same seed with no failure in between - rather than by peeking at generator internals, because that
 * behavior is exactly what a correct CUDA device-resident copy also has to preserve: the probe's output is produced
 * by the real backend kernel reading whatever state is actually resident (host or device) when it runs.
 *
 * <p><b>Contract (B) - re-seed after failure recovers.</b> {@code Nd4j.getRandom().setSeed(s)} after a failure, then
 * a retry, must reproduce a fresh {@code setSeed(s)} run bit for bit, on every backend under test and for both
 * direct op execution and SameDiff {@code output()} (DSP left at its defaults - see
 * {@code DynamicShapePlanExecutor.java} ~line 5887, which binds the plan to the SAME live
 * {@code Nd4j.getRandom()} pointer as eager execution via {@code setPlanRandomGenerator}, so the two call shapes
 * share one contract).
 *
 * <p>Every method below documents, from the native source, the LATEST point at which its op family can fail after
 * binding the generator, and whether that point is before or after the first state mutation. Families where
 * validation runs strictly before any mutation get a direct "failure leaves the generator untouched" test.
 * {@code randomuniform} must validate its output before applying its seed argument.
 *
 * <p>The dropout family is also checked against ADR 0126's seed rule: a nonzero seed fixes the mask and leaves the
 * generator untouched, seed 0 draws the mask from the generator's node state and advances it by the element count.
 */
@Tag(TagNames.RNG)
@NativeTag
@Execution(ExecutionMode.SAME_THREAD)
public class RandomOpFailureAtomicityTest extends BaseNd4jTestWithBackends {

    // ───────────────────────── shared assertion helpers ─────────────────────────

    /**
     * Contract (A): a failed op must not perturb the generator. Proven behaviorally: the probe drawn right after
     * the failing call (from the same seed) must equal the probe drawn with no failing call in between.
     */
    private static void assertFailureDoesNotPerturbGenerator(long seed, Executable failingCall, Supplier<INDArray> probe) {
        Nd4j.getRandom().setSeed(seed);
        INDArray without = probe.get();

        Nd4j.getRandom().setSeed(seed);
        assertThrows(RuntimeException.class, failingCall, "expected the op to fail");
        INDArray withFailure = probe.get();

        assertEquals(without, withFailure,
                "a failed op must not perturb the generator: the next draw must equal what a never-failed run, "
                        + "from the same seed, would have produced");
    }

    /** Contract (B): setSeed(s) after a failure, then a retry, must reproduce a fresh setSeed(s) run bit for bit. */
    private static void assertReseedAfterFailureReproducesFreshRun(long seed, Executable failingCall,
                                                                     Supplier<INDArray> successfulCall) {
        Nd4j.getRandom().setSeed(seed);
        assertThrows(RuntimeException.class, failingCall, "expected the op to fail");

        Nd4j.getRandom().setSeed(seed);
        INDArray retry = successfulCall.get();

        Nd4j.getRandom().setSeed(seed);
        INDArray fresh = successfulCall.get();

        assertEquals(fresh, retry, "setSeed(s) after a failure must reproduce a fresh setSeed(s) run bit for bit");
    }

    /**
     * Baseline generator-binding sanity check for families where no post-binding validation failure is reachable
     * from the public API without risking an out-of-contract native crash (documented per-method below): the same
     * seed reproduces the same draw, and the generator advances after a draw. This is necessary infrastructure for
     * contracts (A)/(B) to mean anything, but it is not itself a failure-atomicity assertion.
     */
    private static void assertReseedReproducible(long seed, Function<DataType, INDArray> draw, DataType[] dtypes) {
        for (DataType type : dtypes) {
            Nd4j.getRandom().setSeed(seed);
            INDArray first = draw.apply(type);
            Nd4j.getRandom().setSeed(seed);
            INDArray again = draw.apply(type);
            assertEquals(first, again, type + ": same seed must reproduce the same draw");
            INDArray advanced = draw.apply(type);
            assertNotEquals(first, advanced, type + ": the generator must advance after a draw");
        }
    }

    private static boolean supportsHalfStorage() {
        return Nd4j.getExecutioner().type() != OpExecutioner.ExecutionerType.VULKAN;
    }

    private static DataType[] floatTypesForThisBackend() {
        return supportsHalfStorage()
                ? new DataType[]{DataType.DOUBLE, DataType.FLOAT, DataType.HALF}
                : new DataType[]{DataType.DOUBLE, DataType.FLOAT};
    }

    // ───────────────────────── randomuniform: validates before seeding ─────────────────────────
    //
    // libnd4j/include/ops/declarable/generic/random/uniform.cpp, CUSTOM_OP_IMPL(randomuniform, ...): the output
    // data type check and the min/max T-argument check run before helpers::applySeedArgument(rng, INT_ARG(1)).
    // applySeedArgument (helpers/random.h) overwrites the generator's root/node state for any nonzero seed, so a
    // call that applied its seed and then failed validation would leave the generator at a state derived from the
    // rejected call's seed. Both rejections below carry a nonzero seed argument to catch that ordering.

    private static INDArray randomUniformDraw(DataType dtype, long length) {
        INDArray shapeVec = Nd4j.createFromArray(new long[]{length});
        DynamicCustomOp op = DynamicCustomOp.builder("randomuniform")
                .addInputs(shapeVec)
                .addIntegerArguments(dtype.toInt())
                .addFloatingPointArguments(0.0, 1.0)
                .build();
        return Nd4j.exec(op)[0];
    }

    private static void badRandomUniformDtypeMismatch(DataType requestedDtype, DataType mismatchedOutputDtype) {
        INDArray shapeVec = Nd4j.createFromArray(new long[]{3, 3});
        INDArray mismatched = Nd4j.create(mismatchedOutputDtype, 3, 3);
        DynamicCustomOp op = DynamicCustomOp.builder("randomuniform")
                .addInputs(shapeVec)
                .addIntegerArguments(requestedDtype.toInt(), 42) // IArg(1) = 42 != 0 -> applySeedArgument mutates
                .addFloatingPointArguments(0.0, 1.0)
                .addOutputs(mismatched) // bypasses DECLARE_SHAPE_FN inference, forces the op-body REQUIRE_TRUE
                .build();
        Nd4j.exec(op);
    }

    private static void badRandomUniformMissingBounds() {
        INDArray shapeVec = Nd4j.createFromArray(new long[]{3, 3});
        DynamicCustomOp op = DynamicCustomOp.builder("randomuniform")
                .addInputs(shapeVec)
                .addIntegerArguments(DataType.DOUBLE.toInt(), 42) // a seed, but neither min/max inputs nor T-arguments
                .addFloatingPointArguments(0.0)
                .addOutputs(Nd4j.create(DataType.DOUBLE, 3, 3))
                .build();
        Nd4j.exec(op);
    }

    /** A rejected {@code randomuniform} call, seed argument included, leaves the generator where it was. */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void uniformValidatesBeforeApplyingItsSeed(Nd4jBackend backend) {
        for (DataType[] pair : new DataType[][]{{DataType.DOUBLE, DataType.FLOAT}, {DataType.FLOAT, DataType.DOUBLE}}) {
            assertFailureDoesNotPerturbGenerator(777,
                    () -> badRandomUniformDtypeMismatch(pair[0], pair[1]),
                    () -> randomUniformDraw(pair[0], 4));
        }
        assertFailureDoesNotPerturbGenerator(779, RandomOpFailureAtomicityTest::badRandomUniformMissingBounds,
                () -> randomUniformDraw(DataType.DOUBLE, 4));
    }

    /** Contract (B) for {@code randomuniform}: setSeed after the failure, then a retry, reproduces a fresh run. */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void uniformReseedAfterFailureReproducesFreshRun(Nd4jBackend backend) {
        assertReseedAfterFailureReproducesFreshRun(778,
                () -> badRandomUniformDtypeMismatch(DataType.DOUBLE, DataType.FLOAT),
                () -> randomUniformDraw(DataType.DOUBLE, 4));
    }

    // ───────────────────────── random_gamma: CLEAN ─────────────────────────
    //
    // libnd4j/include/ops/declarable/generic/random/gamma.cpp, CUSTOM_OP_IMPL(random_gamma, ...):
    //   line 40: REQUIRE_TRUE(areShapesBroadcastable(alpha, beta), ...)   <- VALIDATION
    //   line 45: if (IArg present) applySeedArgument(rng, INT_ARG(0));    <- MUTATION, AFTER
    //   line 47: fillRandomGamma(...)
    // The only op-body validation runs strictly before the only mutation point, so a rejected call cannot have
    // touched the generator.

    private static INDArray randomGammaDraw(DataType dtype) {
        DynamicCustomOp op = DynamicCustomOp.builder("random_gamma")
                .addInputs(Nd4j.createFromArray(new long[]{5}), Nd4j.scalar(dtype, 2.0), Nd4j.scalar(dtype, 1.5))
                .build();
        return Nd4j.exec(op)[0];
    }

    private static void badRandomGammaNonBroadcastable() {
        DynamicCustomOp op = DynamicCustomOp.builder("random_gamma")
                .addInputs(Nd4j.createFromArray(new long[]{2}),
                        Nd4j.create(DataType.FLOAT, 2, 3),
                        Nd4j.create(DataType.FLOAT, 4, 5))
                .addIntegerArguments(99) // present so the test would catch a regression that reorders this after it
                .addOutputs(Nd4j.create(DataType.FLOAT, 2, 2, 3))
                .build();
        Nd4j.exec(op);
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void gammaValidatesBroadcastBeforeTouchingGenerator(Nd4jBackend backend) {
        for (DataType type : new DataType[]{DataType.DOUBLE, DataType.FLOAT}) {
            assertFailureDoesNotPerturbGenerator(101, RandomOpFailureAtomicityTest::badRandomGammaNonBroadcastable,
                    () -> randomGammaDraw(type));
            assertReseedAfterFailureReproducesFreshRun(102, RandomOpFailureAtomicityTest::badRandomGammaNonBroadcastable,
                    () -> randomGammaDraw(type));
        }
    }

    // ───────────────────────── random_multinomial: CLEAN ─────────────────────────
    //
    // libnd4j/include/ops/declarable/generic/random/multinomial.cpp, CUSTOM_OP_IMPL(random_multinomial, ...):
    //   lines 50/52/60/64: REQUIRE_TRUE on input emptiness, sample-count length/value, and logits rank <- VALIDATION
    //   line 76: auto& rng = block.randomGenerator();                                    <- first state touch, AFTER
    // Every REQUIRE_TRUE in the op body precedes the generator fetch.

    private static INDArray randomMultinomialDraw(DataType logitsType) {
        INDArray logits = Nd4j.rand(logitsType, 3, 4);
        INDArray numSamples = Nd4j.scalar(DataType.INT32, 2);
        DynamicCustomOp op = DynamicCustomOp.builder("random_multinomial").addInputs(logits, numSamples).build();
        return Nd4j.exec(op)[0];
    }

    // The rejected calls build their inputs without drawing: Nd4j.rand would advance the generator before the op
    // ever runs, which is not the op's doing.
    private static void badRandomMultinomialWrongSampleLength() {
        INDArray logits = Nd4j.ones(DataType.FLOAT, 3, 4);
        INDArray badSamples = Nd4j.createFromArray(new int[]{2, 3}); // length 2: REQUIRE_TRUE at line 52 rejects
        DynamicCustomOp op = DynamicCustomOp.builder("random_multinomial").addInputs(logits, badSamples).build();
        Nd4j.exec(op);
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void multinomialValidatesSampleCountBeforeTouchingGenerator(Nd4jBackend backend) {
        for (DataType type : new DataType[]{DataType.DOUBLE, DataType.FLOAT}) {
            assertFailureDoesNotPerturbGenerator(201, RandomOpFailureAtomicityTest::badRandomMultinomialWrongSampleLength,
                    () -> randomMultinomialDraw(type));
            assertReseedAfterFailureReproducesFreshRun(202, RandomOpFailureAtomicityTest::badRandomMultinomialWrongSampleLength,
                    () -> randomMultinomialDraw(type));
        }
    }

    // ───────────────────────── set_seed: CLEAN ─────────────────────────
    //
    // libnd4j/include/ops/declarable/generic/random/set_seed.cpp, CUSTOM_OP_IMPL(set_seed, ...):
    //   line 47: REQUIRE_TRUE(input->isScalar(), ...)        <- VALIDATION (when a scalar input is given)
    //   line 50: REQUIRE_TRUE(false, ..., "either IArg or scalar input should be provided")  <- VALIDATION
    //   line 56: helpers::applySeedArgument(rng, seed);       <- MUTATION, AFTER both checks
    // Calling the op with neither an IArg nor an input hits line 50 before any mutation.

    private static void badSetSeedNoArguments() {
        Nd4j.exec(DynamicCustomOp.builder("set_seed").build());
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void setSeedRequiresASeedBeforeMutatingState(Nd4jBackend backend) {
        assertFailureDoesNotPerturbGenerator(301, RandomOpFailureAtomicityTest::badSetSeedNoArguments,
                () -> randomUniformDraw(DataType.DOUBLE, 4));
        assertReseedAfterFailureReproducesFreshRun(302, RandomOpFailureAtomicityTest::badSetSeedNoArguments,
                () -> randomUniformDraw(DataType.DOUBLE, 4));
    }

    // ───────────────────────── random_crop ─────────────────────────
    //
    // libnd4j/include/ops/declarable/generic/random/random_crop.cpp, CUSTOM_OP_IMPL(random_crop, ...):
    //   lines 47-51: for every dimension e, REQUIRE_TRUE(shape[e] <= input.sizeAt(e), ...)      <- VALIDATION
    //   line 53: return helpers::randomCropFunctor(block, input, shape, output, seed);           <- MUTATION, AFTER
    // DECLARE_SHAPE_FN builds output's shape directly from the "shape" input vector (random_crop.cpp:56-65), so
    // output->sizeAt(d) == shape->e(d) by construction; the per-dimension REQUIRE_TRUE above therefore validates
    // exactly the invariant randomCropFunctor's internals need (offsets = input.sizeAt(d) - size + 1 >= 1) before
    // the helper - where applySeedArgument/rewindH live - ever runs. randomCropFunctor's own
    // helpers/impl/random_crop.cpp has no separate guard, but it needs none: the op-level REQUIRE_TRUE above already
    // covers the invariant the helper depends on.

    private static INDArray randomCropDraw(DataType dtype) {
        INDArray input = Nd4j.rand(dtype, 4, 4);
        INDArray shape = Nd4j.createFromArray(new long[]{2, 2});
        DynamicCustomOp op = DynamicCustomOp.builder("random_crop").addInputs(input, shape).addIntegerArguments(0).build();
        return Nd4j.exec(op)[0];
    }

    private static void badRandomCropOversizedShape() {
        INDArray input = Nd4j.ones(DataType.FLOAT, 4, 4);
        INDArray shape = Nd4j.createFromArray(new long[]{5, 2}); // 5 > input.sizeAt(0) == 4
        DynamicCustomOp op = DynamicCustomOp.builder("random_crop").addInputs(input, shape).addIntegerArguments(0).build();
        Nd4j.exec(op);
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void randomCropValidatesPerDimensionBoundsBeforeTouchingGenerator(Nd4jBackend backend) {
        for (DataType type : floatTypesForThisBackend()) {
            assertFailureDoesNotPerturbGenerator(401, RandomOpFailureAtomicityTest::badRandomCropOversizedShape,
                    () -> randomCropDraw(type));
            assertReseedAfterFailureReproducesFreshRun(402, RandomOpFailureAtomicityTest::badRandomCropOversizedShape,
                    () -> randomCropDraw(type));
        }
    }

    // ───────────────────────── token_sample: CLEAN ─────────────────────────
    //
    // libnd4j/include/ops/declarable/generic/nn/token_sample.cpp, CUSTOM_OP_IMPL(token_sample, ...):
    //   line 38: REQUIRE_TRUE(rank >= 1 && rank <= 3, ...)                                  <- VALIDATION, FIRST
    //   line 50: REQUIRE_TRUE(maskWellFormed, ...)                                          <- VALIDATION
    //   line 65: REQUIRE_TRUE(tailWellFormed, ...)                                          <- VALIDATION
    //   lines 71-73 / 77-78: helpers::tokenSampleMasked(..., block.randomGenerator(), ...)   <- MUTATION, AFTER ALL
    // Unlike what an earlier pass over this file assumed, tokenSampleMasked is handed the context's PERSISTENT
    // generator by reference (not a transient, locally-seeded one), so this family is "validates before touching
    // the shared generator" like gamma/multinomial. All three REQUIRE_TRUE precede the only mutation point (both
    // call sites, suppressing or not).

    private static INDArray tokenSampleDraw() {
        INDArray logits = Nd4j.rand(DataType.FLOAT, 4, 10);
        DynamicCustomOp op = DynamicCustomOp.builder("token_sample").addInputs(logits).build();
        return Nd4j.exec(op)[0];
    }

    private static void badTokenSampleRank() {
        INDArray logits = Nd4j.ones(DataType.FLOAT, 2, 2, 2, 2); // rank 4: rejected by line 38
        DynamicCustomOp op = DynamicCustomOp.builder("token_sample").addInputs(logits).build();
        Nd4j.exec(op);
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void tokenSampleValidatesRankBeforeTouchingGenerator(Nd4jBackend backend) {
        assertFailureDoesNotPerturbGenerator(501, RandomOpFailureAtomicityTest::badTokenSampleRank,
                RandomOpFailureAtomicityTest::tokenSampleDraw);
        assertReseedAfterFailureReproducesFreshRun(502, RandomOpFailureAtomicityTest::badTokenSampleRank,
                RandomOpFailureAtomicityTest::tokenSampleDraw);
    }

    // ───────────────────────── dropout family: seeded vs unseeded (ADR 0126) ─────────────────────────
    //
    // libnd4j/include/ops/declarable/helpers/dropout.h: the mask stream is RandomGenerator(DROPOUT_ROOT_SEED, node)
    // and keep(n) = relativeT<float>(n) < keepProb. A nonzero seed is the node, so the mask is fixed and the context
    // generator (Nd4j.getRandom() in eager execution) is untouched. Seed 0 takes the node from the context generator
    // and then advances it by one rewindH(element count), leaving the root alone. Every REQUIRE_TRUE in the dropout
    // and alpha_dropout bodies (keep probability, shapes, types, noise shape; generic/random/dropout.cpp) runs before
    // the helper, the only place the generator is read or advanced, so a rejected call leaves it as it was in either
    // mode. fused_bias_dropout_residual follows the same contract and draws only in training with p > 0.
    // dropout_bp and alpha_dropout_bp replay a given mask and draw nothing.

    private static final long DROPOUT_ROOT_SEED = 3019L;
    private static final int DROPOUT_ROWS = 8;
    private static final int DROPOUT_COLS = 8;
    private static final long DROPOUT_LENGTH = (long) DROPOUT_ROWS * DROPOUT_COLS;
    private static final String[] DROPOUT_OPS = {"dropout", "alpha_dropout"};

    /** Runs dropout or alpha_dropout on ones(8, 8) and returns the keep mask (output 1). */
    private static INDArray dropoutMask(String opName, double keepProb, long seed) {
        INDArray input = Nd4j.ones(DataType.FLOAT, DROPOUT_ROWS, DROPOUT_COLS);
        DynamicCustomOp.DynamicCustomOpsBuilder builder = DynamicCustomOp.builder(opName).addInputs(input)
                .addIntegerArguments(seed);
        if ("alpha_dropout".equals(opName)) {
            builder.addFloatingPointArguments(keepProb, 1.5, 0.25, -1.75); // keep, alpha, beta, alphaPrime
        } else {
            builder.addFloatingPointArguments(keepProb);
        }
        return Nd4j.exec(builder.build())[1];
    }

    /** fused_bias_dropout_residual on ones(8, 8) with zero bias and residual: kept elements read 1 / (1 - p). */
    private static INDArray fusedDropoutOutput(double dropoutProb, long seed, boolean training) {
        INDArray input = Nd4j.ones(DataType.FLOAT, DROPOUT_ROWS, DROPOUT_COLS);
        INDArray bias = Nd4j.zeros(DataType.FLOAT, DROPOUT_COLS);
        INDArray residual = Nd4j.zeros(DataType.FLOAT, DROPOUT_ROWS, DROPOUT_COLS);
        return Nd4j.exec(new FusedBiasDropoutResidual(input, bias, residual, null, dropoutProb, seed, training))[0];
    }

    /** graph::RandomGenerator(root, node).relativeT&lt;float&gt;(index); node 0 maps to the default 1298567341. */
    private static float relativeFloat(long root, long node, long index) {
        return PhiloxReference.uniformFloat(root, node == 0L ? 1298567341L : node, index);
    }

    /** graph::RandomGenerator::rewindH(steps) applied to a node state. */
    private static long rewound(long node, long steps) {
        int s0 = (int) node;
        int s1 = (int) (node >>> 32);
        s1 ^= s0;
        int v0 = Integer.rotateLeft(s0, 26) ^ s1 ^ (s1 << 9);
        int v1 = Integer.rotateLeft(s1, 13);
        long advanced = (v0 & 0xFFFFFFFFL) | ((long) v1 << 32);
        return advanced ^ (steps ^ 0xdeadbeefL);
    }

    /** Asserts {@code mask} (1 = kept, 0 = dropped) is the dropout family draw of the given node. */
    private static void assertDropoutDraw(INDArray mask, long node, double keepProb, String label) {
        float[] values = mask.dup().data().asFloat();
        assertEquals(DROPOUT_LENGTH, values.length, label + ": mask length");
        for (int n = 0; n < values.length; n++) {
            boolean keep = (double) relativeFloat(DROPOUT_ROOT_SEED, node, n) < keepProb;
            assertEquals(keep ? 1.0f : 0.0f, values[n], 0.0f, label + ": mask element " + n);
        }
    }

    /** The keep mask of a fused output: nonzero where kept. */
    private static INDArray fusedKeepMask(INDArray output) {
        float[] values = output.dup().data().asFloat();
        float[] mask = new float[values.length];
        for (int n = 0; n < values.length; n++) mask[n] = values[n] != 0.0f ? 1.0f : 0.0f;
        return Nd4j.createFromArray(mask);
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void seededDropoutFamilyFixesTheMaskAndLeavesTheGenerator(Nd4jBackend backend) {
        for (String opName : DROPOUT_OPS) {
            Nd4j.getRandom().setSeed(314159);
            long root0 = Nd4j.getRandom().rootState();
            long node0 = Nd4j.getRandom().nodeState();

            INDArray mask = dropoutMask(opName, 0.5, 11);
            assertDropoutDraw(mask, 11, 0.5, opName + " seed 11");
            assertEquals(root0, Nd4j.getRandom().rootState(), opName + ": a seeded call touched the generator root");
            assertEquals(node0, Nd4j.getRandom().nodeState(), opName + ": a seeded call touched the generator node");
            assertEquals(mask, dropoutMask(opName, 0.5, 11), opName + ": a nonzero seed must fix the mask");
        }

        Nd4j.getRandom().setSeed(314159);
        long root0 = Nd4j.getRandom().rootState();
        long node0 = Nd4j.getRandom().nodeState();
        INDArray fused = fusedDropoutOutput(0.5, 11, true);
        assertDropoutDraw(fusedKeepMask(fused), 11, 0.5, "fused_bias_dropout_residual seed 11");
        assertEquals(root0, Nd4j.getRandom().rootState(), "fused: a seeded call touched the generator root");
        assertEquals(node0, Nd4j.getRandom().nodeState(), "fused: a seeded call touched the generator node");
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void unseededDropoutFamilyDrawsFromAndAdvancesTheGenerator(Nd4jBackend backend) {
        for (String opName : DROPOUT_OPS) {
            Nd4j.getRandom().setSeed(271828);
            long root0 = Nd4j.getRandom().rootState();
            long node0 = Nd4j.getRandom().nodeState();

            INDArray first = dropoutMask(opName, 0.5, 0);
            assertDropoutDraw(first, node0, 0.5, opName + " first unseeded call");
            assertEquals(root0, Nd4j.getRandom().rootState(), opName + ": the draw must leave the root alone");
            long node1 = Nd4j.getRandom().nodeState();
            assertEquals(rewound(node0, DROPOUT_LENGTH), node1,
                    opName + ": the node must advance by exactly one rewindH(element count)");

            INDArray second = dropoutMask(opName, 0.5, 0);
            assertDropoutDraw(second, node1, 0.5, opName + " second unseeded call");
            assertNotEquals(first, second, opName + ": the next unseeded call must draw a new mask");

            Nd4j.getRandom().setSeed(271828);
            assertEquals(first, dropoutMask(opName, 0.5, 0), opName + ": the same generator seed reproduces the mask");
        }

        Nd4j.getRandom().setSeed(271828);
        long root0 = Nd4j.getRandom().rootState();
        long node0 = Nd4j.getRandom().nodeState();
        INDArray fused = fusedDropoutOutput(0.5, 0, true);
        assertDropoutDraw(fusedKeepMask(fused), node0, 0.5, "fused_bias_dropout_residual unseeded");
        assertEquals(root0, Nd4j.getRandom().rootState(), "fused: the draw must leave the root alone");
        assertEquals(rewound(node0, DROPOUT_LENGTH), Nd4j.getRandom().nodeState(),
                "fused: the node must advance by exactly one rewindH(element count)");
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void fusedDropoutWithoutAMaskLeavesTheGenerator(Nd4jBackend backend) {
        INDArray expected = Nd4j.ones(DataType.FLOAT, DROPOUT_ROWS, DROPOUT_COLS);
        // Inference, and training with p == 0, draw nothing even unseeded (the op's random-state argument gate).
        for (boolean training : new boolean[]{false, true}) {
            double p = training ? 0.0 : 0.5;
            Nd4j.getRandom().setSeed(161803);
            long root0 = Nd4j.getRandom().rootState();
            long node0 = Nd4j.getRandom().nodeState();
            assertEquals(expected, fusedDropoutOutput(p, 0, training), "training=" + training + ", p=" + p);
            assertEquals(root0, Nd4j.getRandom().rootState(), "training=" + training + ": root touched");
            assertEquals(node0, Nd4j.getRandom().nodeState(), "training=" + training + ": node touched");
        }
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void rejectedDropoutFamilyCallLeavesTheGenerator(Nd4jBackend backend) {
        for (String opName : DROPOUT_OPS) {
            for (long seed : new long[]{0, 11}) {
                Nd4j.getRandom().setSeed(314159);
                long root0 = Nd4j.getRandom().rootState();
                long node0 = Nd4j.getRandom().nodeState();
                assertThrows(RuntimeException.class, () -> dropoutMask(opName, -0.5, seed),
                        opName + ": expected an invalid keep probability to be rejected");
                assertEquals(root0, Nd4j.getRandom().rootState(), opName + " seed " + seed + ": root touched");
                assertEquals(node0, Nd4j.getRandom().nodeState(), opName + " seed " + seed + ": node touched");
            }
        }
        for (long seed : new long[]{0, 11}) {
            Nd4j.getRandom().setSeed(314159);
            long root0 = Nd4j.getRandom().rootState();
            long node0 = Nd4j.getRandom().nodeState();
            assertThrows(RuntimeException.class, () -> fusedDropoutOutput(1.5, seed, true),
                    "fused: expected an out-of-range dropout probability to be rejected");
            assertEquals(root0, Nd4j.getRandom().rootState(), "fused seed " + seed + ": root touched");
            assertEquals(node0, Nd4j.getRandom().nodeState(), "fused seed " + seed + ": node touched");
        }
    }

    // SameDiff output() with DSP at its defaults: the plan binds the live Nd4j.getRandom(), so every execution of
    // an unseeded training fused_bias_dropout_residual draws a new mask (on CUDA also across graph replays, where the
    // node is read on the device) and the same generator seed reproduces the sequence.

    private static SameDiff fusedDropoutGraph() {
        SameDiff sd = SameDiff.create();
        SDVariable input = sd.placeHolder("input", DataType.FLOAT, DROPOUT_ROWS, DROPOUT_COLS);
        SDVariable bias = sd.constant("bias", Nd4j.zeros(DataType.FLOAT, DROPOUT_COLS));
        SDVariable residual = sd.constant("residual", Nd4j.zeros(DataType.FLOAT, DROPOUT_ROWS, DROPOUT_COLS));
        sd.nn().fusedBiasDropoutResidual("out", input, bias, residual, 0.5, true);
        return sd;
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void sameDiffUnseededFusedDropoutDrawsANewMaskPerExecution(Nd4jBackend backend) {
        INDArray ones = Nd4j.ones(DataType.FLOAT, DROPOUT_ROWS, DROPOUT_COLS);
        int executions = 6;
        SameDiff sd = fusedDropoutGraph();

        Nd4j.getRandom().setSeed(1123);
        INDArray[] masks = new INDArray[executions];
        for (int i = 0; i < executions; i++) {
            long node = Nd4j.getRandom().nodeState();
            masks[i] = fusedKeepMask(sd.output(Collections.singletonMap("input", ones), "out").get("out"));
            assertDropoutDraw(masks[i], node, 0.5, "execution " + i);
            if (i > 0) assertNotEquals(masks[i - 1], masks[i], "execution " + i + " must draw a new mask");
        }

        Nd4j.getRandom().setSeed(1123);
        for (int i = 0; i < executions; i++) {
            INDArray again = fusedKeepMask(sd.output(Collections.singletonMap("input", ones), "out").get("out"));
            assertEquals(masks[i], again, "the same generator seed reproduces execution " + i);
        }
    }

    // ───────────────────────── random_shuffle: NO REACHABLE FAILURE (documented gap) ─────────────────────────
    //
    // libnd4j/include/ops/declarable/helpers/{cpu,cuda}/randomShuffle.cpp(.cu): the vector path (fisherYates /
    // mergeShuffle kernels, acquire -> kernels -> advance) and the non-vector host path (row swaps, then
    // rng.rewindH + randomStateHostWritten) both run unconditionally with no REQUIRE_TRUE between binding and the
    // state mutation. The one THROW_EXCEPTION in the CUDA helper ("random_shuffle: non-vector row permutation
    // requires live host execution, not CUDA capture", randomShuffle.cu:202) fires BEFORE any draw and only inside
    // an active CUDA graph capture - not reachable from a plain platform-tests JVM call, and risky to force (it
    // requires driving DSP into capture and is the kind of path the project's "no sync APIs, no forced capture
    // state" rules warn against manufacturing ad hoc). This family therefore gets only the baseline
    // reseed-reproducibility sanity check; contracts (A)/(B) are vacuous here because no failure is reachable.

    private static INDArray randomShuffleDraw(DataType dtype) {
        INDArray input = Nd4j.linspace(dtype, 1, 20, 1); // dtype, lower=1, num=20, step=1
        DynamicCustomOp op = DynamicCustomOp.builder("random_shuffle").addInputs(input).build();
        return Nd4j.exec(op)[0];
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void randomShuffleHasNoReachablePostBindingFailure(Nd4jBackend backend) {
        assertReseedReproducible(601, RandomOpFailureAtomicityTest::randomShuffleDraw, floatTypesForThisBackend());
    }

    // ───── random_bernoulli / random_exponential / random_normal / random_poisson: VACUOUS (no REQUIRE_TRUE) ─────
    //
    // bernoulli.cpp, exponential.cpp, normal.cpp, poisson.cpp: none of these four CUSTOM_OP_IMPL bodies contain a
    // single REQUIRE_TRUE. Each fetches block.randomGenerator() (poisson explicitly; the other three implicitly via
    // RandomLauncher::fill*) and calls straight into its RandomLauncher helper with no validation in between. There
    // is therefore no post-binding failure reachable from valid-shaped Java-level arguments; manufacturing one would
    // mean feeding a malformed shape vector into ConstantShapeHelper, which is unverified, native-crash-risk
    // territory rather than a clean REQUIRE_TRUE, so it is not attempted here (same reasoning as random_shuffle and
    // random_crop above). Each gets the baseline
    // reseed-reproducibility check instead, which still regresses if the op ever stops reading the
    // bound generator correctly.

    private static INDArray bernoulliDraw(DataType dtype) {
        DynamicCustomOp op = DynamicCustomOp.builder("random_bernoulli")
                .addInputs(Nd4j.createFromArray(new long[]{8})).addFloatingPointArguments(0.4)
                .addOutputs(Nd4j.create(dtype, 8)).build();
        Nd4j.exec(op);
        return op.outputArguments().get(0);
    }

    private static INDArray exponentialDraw(DataType dtype) {
        DynamicCustomOp op = DynamicCustomOp.builder("random_exponential")
                .addInputs(Nd4j.createFromArray(new long[]{8})).addFloatingPointArguments(1.5)
                .addOutputs(Nd4j.create(dtype, 8)).build();
        Nd4j.exec(op);
        return op.outputArguments().get(0);
    }

    private static INDArray normalDraw(DataType dtype) {
        DynamicCustomOp op = DynamicCustomOp.builder("random_normal")
                .addInputs(Nd4j.createFromArray(new long[]{8})).addFloatingPointArguments(0.0, 1.0)
                .addOutputs(Nd4j.create(dtype, 8)).build();
        Nd4j.exec(op);
        return op.outputArguments().get(0);
    }

    private static INDArray poissonDraw(DataType dtype) {
        DynamicCustomOp op = DynamicCustomOp.builder("random_poisson")
                .addInputs(Nd4j.createFromArray(new long[]{8}), Nd4j.scalar(dtype, 3.0)).build();
        return Nd4j.exec(op)[0];
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void bernoulliHasNoPostBindingValidation(Nd4jBackend backend) {
        assertReseedReproducible(701, RandomOpFailureAtomicityTest::bernoulliDraw, floatTypesForThisBackend());
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void exponentialHasNoPostBindingValidation(Nd4jBackend backend) {
        assertReseedReproducible(702, RandomOpFailureAtomicityTest::exponentialDraw, floatTypesForThisBackend());
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void normalHasNoPostBindingValidation(Nd4jBackend backend) {
        assertReseedReproducible(703, RandomOpFailureAtomicityTest::normalDraw, floatTypesForThisBackend());
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void poissonHasNoPostBindingValidation(Nd4jBackend backend) {
        assertReseedReproducible(704, RandomOpFailureAtomicityTest::poissonDraw,
                new DataType[]{DataType.DOUBLE, DataType.FLOAT});
    }

    // ───────────────────────── legacy random ops (LegacyRandomOp / random_ops.h): CLEAN ─────────────────────────
    //
    // libnd4j/include/ops/declarable/impl/LegacyRandomOp.cpp: every REQUIRE_TRUE (argument-shape/scalar/presence
    // checks for Uniform, DropOut, Gaussian, Bernoulli, Binomial, LogNormal, TruncatedNormal, Poisson, Gamma,
    // AlphaDropOut) runs before the single, common NativeOpExecutioner::execRandom dispatch at the bottom of the
    // switch, which is the only place a legacy random op binds and mutates the generator. Separately, the Java-level
    // wrapper rejects a parameter array whose dtype does not match the output's dtype before native execution even
    // starts (established, working pattern: LegacyPoissonGammaSamplerTest#parameterArraysOfAnotherTypeAreRejected).
    // That proven trigger is reused here to provoke the failure for this family.

    private static INDArray legacyBernoulliDraw(DataType dtype, double p) {
        INDArray z = Nd4j.create(dtype, 16);
        return Nd4j.getExecutioner().exec(new BernoulliDistribution(z, p), Nd4j.getRandom());
    }

    private static void badLegacyBernoulliMismatchedProbabilitiesDtype() {
        INDArray z = Nd4j.create(DataType.FLOAT, 16);
        INDArray probabilities = Nd4j.valueArrayOf(new long[]{16}, 0.5, DataType.DOUBLE);
        Nd4j.getExecutioner().exec(new BernoulliDistribution(z, probabilities), Nd4j.getRandom());
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void legacyBernoulliRejectsMismatchedParameterTypeBeforeMutatingState(Nd4jBackend backend) {
        for (DataType type : new DataType[]{DataType.DOUBLE, DataType.FLOAT}) {
            assertFailureDoesNotPerturbGenerator(801, RandomOpFailureAtomicityTest::badLegacyBernoulliMismatchedProbabilitiesDtype,
                    () -> legacyBernoulliDraw(type, 0.5));
            assertReseedAfterFailureReproducesFreshRun(802, RandomOpFailureAtomicityTest::badLegacyBernoulliMismatchedProbabilitiesDtype,
                    () -> legacyBernoulliDraw(type, 0.5));
        }
    }

    // ───────────────────────── dot_product_attention_v2 dropout: CLEAN ─────────────────────────
    //
    // libnd4j/include/ops/declarable/generic/nn/dot_product_attention_v2.cpp: the dropout-range REQUIRE_TRUE
    // ("dropout >= 0.0 && dropout <= 1.0", line 383) and every rank/divisibility/dtype REQUIRE_TRUE (lines 48/50/53,
    // 75, 84, 130, 468) precede both stateful calls into FlashAttentionHelper::forwardMasked /
    // forwardMaskedQuantised (lines 567-570 / 510-512), which is where the attention-local seed-0
    // dropOutFunctor(..., graph::RandomGenerator&, ...) call (libnd4j/include/ops/declarable/helpers/
    // dropout.h) actually touches the persistent generator (per ADR 0126 / AttentionDropoutRandomStateTest,
    // already in this repo, which proves the binding works correctly end to end). FlashAttentionHelper's own
    // internal ordering between its entry and its first draw was not independently re-read in this pass - see the
    // final report for this as an explicit residual coverage gap - but every REQUIRE_TRUE reachable from the
    // op's own body is confirmed to run before either helper call.

    private static INDArray deterministicAttentionOperand(int offset) {
        INDArray flat = Nd4j.create(DataType.FLOAT, 96);
        for (int i = 0; i < 96; i++) flat.putScalar(i, Math.sin(offset + i) * 0.5);
        return flat.reshape(2, 6, 8);
    }

    private static SameDiff attentionGraph(double dropout, boolean training) {
        SameDiff sd = SameDiff.create();
        SDVariable q = sd.var("q", deterministicAttentionOperand(1));
        SDVariable k = sd.var("k", deterministicAttentionOperand(2));
        SDVariable v = sd.var("v", deterministicAttentionOperand(3));
        sd.nn().dotProductAttentionV2("out", q, v, k, null, null, 0.0, dropout, false, training);
        return sd;
    }

    private static INDArray attentionRun(SameDiff sd) {
        return sd.output(Collections.emptyMap(), "out").get("out").dup();
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void attentionValidatesDropoutRangeBeforeTouchingGenerator(Nd4jBackend backend) {
        assertFailureDoesNotPerturbGenerator(901,
                () -> attentionRun(attentionGraph(-0.5, true)),
                () -> attentionRun(attentionGraph(0.5, true)));
        assertReseedAfterFailureReproducesFreshRun(902,
                () -> attentionRun(attentionGraph(-0.5, true)),
                () -> attentionRun(attentionGraph(0.5, true)));
    }

    // ───────────────────────── SameDiff output(): placeholder-value-driven failure ─────────────────────────
    //
    // Required coverage: a graph with a random op followed by an op that fails at runtime only because of a
    // placeholder VALUE (not its declared shape/dtype), exercised through SameDiff.output() with DSP at its
    // defaults. DynamicShapePlanExecutor.setPlanRandomGenerator (~line 5887) binds the SAME live Nd4j.getRandom()
    // pointer the plan reads from before every execution, so this is the DSP-path analog of the direct-exec tests
    // above. The random draw itself legitimately completes (and legitimately advances the generator) before the
    // later reshape fails on the bad placeholder - the failure is not a validation-after-mutation bug in the random
    // op, it is a normal successful random op followed by an unrelated, later failure - so contract (A)'s "a failed
    // op leaves the generator untouched" framing does not cleanly apply to the op that actually touched the
    // generator; it is deliberately not asserted here for that reason. Contract (B) - reseed, retry, compare against
    // a fresh SameDiff instance - is asserted in full.

    private static SameDiff reshapeGraph() {
        SameDiff sd = SameDiff.create();
        SDVariable targetShape = sd.placeHolder("targetShape", DataType.INT64, -1);
        SDVariable rnd = sd.random().uniform("rnd", 0.0, 1.0, DataType.FLOAT, 12);
        sd.reshape("out", rnd, targetShape);
        return sd;
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void sameDiffReseedAfterPlaceholderDrivenFailureReproducesFreshRun(Nd4jBackend backend) {
        INDArray badShape = Nd4j.createFromArray(new long[]{5, 5}); // product 25 != 12: fails only at execution
        INDArray goodShape = Nd4j.createFromArray(new long[]{3, 4}); // product 12: matches the random op's output

        SameDiff sd = reshapeGraph();

        Nd4j.getRandom().setSeed(1001);
        assertThrows(RuntimeException.class,
                () -> sd.output(Collections.singletonMap("targetShape", badShape), "out"),
                "expected the placeholder-driven reshape to fail at execution");

        Nd4j.getRandom().setSeed(1001);
        INDArray retry = sd.output(Collections.singletonMap("targetShape", goodShape), "out").get("out").dup();

        Nd4j.getRandom().setSeed(1001);
        SameDiff fresh = reshapeGraph();
        INDArray freshRun = fresh.output(Collections.singletonMap("targetShape", goodShape), "out").get("out").dup();

        assertEquals(freshRun, retry,
                "setSeed(s) after the placeholder-driven failure, then a retry, must reproduce a brand-new "
                        + "SameDiff instance's setSeed(s) run bit for bit");
    }

    @Override
    public char ordering() {
        return 'c';
    }
}
