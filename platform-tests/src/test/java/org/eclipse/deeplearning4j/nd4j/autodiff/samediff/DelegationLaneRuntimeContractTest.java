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
import org.junit.jupiter.api.extension.RegisterExtension;
import org.junit.jupiter.api.extension.TestExecutionExceptionHandler;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.diagnostics.DspDiagnostics;
import org.nd4j.autodiff.samediff.internal.InferenceSession;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Nd4j;

import java.nio.ByteBuffer;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.List;
import java.util.Map;
import java.util.stream.Collectors;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assertions.fail;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * One shared DELEGATION-LANE RUNTIME CONTRACT suite, parameterized over every {@link LaneUnderTest}
 * that compiles a lane's own "island" (a contiguous run of plan slots fused into one backend-native
 * sub-graph, per {@code OpenVinoGraphBackend.h:53}): {@link LaneUnderTest#OPENVINO},
 * {@link LaneUnderTest#ONEDNN_GRAPH}, {@link LaneUnderTest#MLX}, {@link LaneUnderTest#ARM_ACL}, and
 * {@link LaneUnderTest#ANDROID_NNAPI}. {@link #delegationLanes()} is the single, exhaustive source
 * of the lane list; a lane the active build does not load reports SKIPPED with
 * {@link LaneUnderTest#assumptionMessage()} via {@link #assumeTrue(boolean, String)} -- never a
 * silent pass (ARM_ACL/ANDROID_NNAPI/MLX are all expected to skip on a plain x86 CPU build; only
 * OPENVINO and ONEDNN_GRAPH are expected to be {@link LaneUnderTest#available()} there).
 *
 * <p>Every island built here is the same two-stage FLOAT32 shape: a pass-through
 * ({@link SameDiff#identity(String, SDVariable)}) of the caller's placeholder, then one op the task
 * that motivated this suite names as the concrete bug carrier -- a deterministic special-function op
 * ({@code lgamma}, {@link #buildDeterministicIslandGraph}) for the aliasing/idempotence/freshness
 * contracts, or an input-dependent random op ({@code dropout}, {@link #buildRandomIslandGraph}) for
 * the RNG contract. Neither op is asserted to land inside a {@code NativeSlotRegion} ("SUPPLY")
 * splice for every lane on every call -- whether a given op needs that splice is an internal
 * admission detail owned by each backend's own {@code ExprOp}/{@code TensorOp} coverage and can
 * shift over time; the contracts below are deliberately mechanism-agnostic observable
 * properties of the lane's RUNTIME, true regardless of whether this particular op happens to take
 * the SUPPLY path or the lane's own fused path on a given backend/build. (oneDNN Graph and OpenVINO
 * run no native region and list no {@code lgamma}: their deterministic islands are described below.)
 *
 * <p>oneDNN Graph is a delegation lane in the ADR-0184 sense: it is the list of ops the library
 * implements and it runs no native region. {@code lgamma} and {@code dropout} are not on that list
 * (strict {@code GraphExecutionMode.ONEDNN} fails closed on them) and the library has no random op
 * that could bind a generator, so its rows run the deterministic contracts over an island of one op
 * the lane lists ({@link #buildIslandGraph}, {@link #buildPassThroughIslandGraph}) and are absent
 * from the random-state contracts ({@link #randomStateLanes()}).
 *
 * <p>OpenVINO is a delegation lane too (ADR-0184): its vendor op list is the opset's ops the
 * plugin implements, and it runs no native region and composes nothing to cover an op the opset
 * lacks. {@code lgamma} is not on the list (the opset has no lgamma op), so its deterministic
 * contracts run over the pass-through / {@code sqrt} / pass-through island of
 * {@link #buildOpenVinoIslandGraph}: {@code sqrt} is a listed, exactly rounded op that rewrites every
 * element of the positive inputs this suite feeds. OpenVINO compiles its own counter-based random
 * rows (the generator state is a runtime-state operand the backend stages and commits through the
 * central {@code RuntimeStateStaging}), so it stays in the random-state contracts. One row is the
 * exception: the Knuth limit {@code exp(-lambda)} that {@code random_poisson}'s program walks is
 * {@code OpenVINO v0::Exp}, the plugin's own JIT polynomial emitter, which the list admits unconditionally. The lane
 * hosts that island like every other random row, and {@link #rngRebindingHoldsAcrossRandomFamily} holds it to the
 * native draws at both seeds.
 *
 * <p><b>Known production bugs this suite stands over (see
 * {@code ADRs/0126 - Random state in SameDiff execution.md} for status):</b>
 * <ul>
 *   <li>OpenVINO's CPU plugin can in-place a node's output onto a {@code Parameter}
 *       zero-copy-bound to the CALLER's input buffer ({@code OpenVinoGraphBackend::executeSegment}
 *       binds the caller's host buffers directly) -- {@link #callerInputBufferByteIdenticalAfterIslandExecution}
 *       and {@link #outputsAreCorrectEvenWhenShapesAllowInPlacing} stand directly over this. The
 *       lane runs no native region (ADR-0184), so the node is one the lane compiled itself. This
 *       suite changes no production file.</li>
 *   <li>{@code NativeSlotRegion::execute()} runs an admitted random op in a scratch {@code Context}
 *       with no bound generator for backends that do not pass
 *       {@code callerBindsRandomGenerator=true} at their admission call site. Per ADR-0126,
 *       ACL/MLX bind correctly (oneDNN Graph lists no random op and runs no native region, so it
 *       binds no generator). OpenVINO has no native region to bind one to: a random row it hosts is
 *       compiled by the lane, and its generator state is a runtime-state operand that
 *       {@code OpenVinoGraphBackend::executeSegment} stages from the live generator
 *       ({@code kernelspec::RuntimeStateStaging}) before each {@code request.infer()} and commits
 *       after it. {@link #rngDrawsExactlyOncePerLogicalExecutionAndMatchesNativeSequence} is the
 *       standing assertion for this and holds for {@code OPENVINO} too.</li>
 *   <li>OpenVINO's VERIFY diagnostic ({@code OpenVinoGraphBackend::executeSegment}) already forces a
 *       second, fresh {@code InferRequest::infer()} per call as a self-check and logs
 *       {@code "... input[i] across infer WRITTEN"} when a plugin in-places onto a bound input.
 *       {@link #retryOrReinferPathDoesNotChangeOutputsOrRngState} forces this path (there is no
 *       production "retry" for oneDNN Graph/ACL/MLX/NNAPI on this tree -- grepped, see the coordinator
 *       report -- so those lanes fall back to a general replay-idempotence baseline instead of
 *       inventing a forcing hook that does not exist in production).</li>
 * </ul>
 *
 * <p>Scope: this file is pure {@code platform-tests} Java. No libnd4j file is touched by this
 * suite -- every assertion below is observable from Java alone (raw {@code INDArray} bytes, raw-bit
 * value signatures, and the already-existing VERIFY diagnostic's JSON report), so no new native
 * diagnostic hook was needed.
 */
public class DelegationLaneRuntimeContractTest {

    private static Stream<LaneUnderTest> delegationLanes() {
        return Stream.of(LaneUnderTest.OPENVINO, LaneUnderTest.ONEDNN_GRAPH, LaneUnderTest.MLX,
                LaneUnderTest.ARM_ACL, LaneUnderTest.ANDROID_NNAPI);
    }

    /** The delegation lanes that can run a random op: {@link #delegationLanes()} without oneDNN Graph, whose
     *  library has no random op and which runs no native region to carry one (ADR-0184). */
    private static Stream<LaneUnderTest> randomStateLanes() {
        return Stream.of(LaneUnderTest.OPENVINO, LaneUnderTest.MLX, LaneUnderTest.ARM_ACL,
                LaneUnderTest.ANDROID_NNAPI);
    }

    /** Every lane pin this test took ({@link #forceLane}); all are closed after the test, in any order. */
    private final List<LaneUnderTest.LanePin> pins = new ArrayList<>();

    /** A failure naming a pinned rule is that op's red on its lane ({@link LaneUnderTest.LanePin#attributed}). */
    @RegisterExtension
    final TestExecutionExceptionHandler pinAttribution = (extensionContext, failure) -> {
        if (failure instanceof RuntimeException)
            for (LaneUnderTest.LanePin pin : pins)
                pin.attributed((RuntimeException) failure, null, extensionContext.getDisplayName());
        throw failure;
    };

    @AfterEach
    void resetDiagnosticsAndDsp() {
        AssertionError unclosed = null;
        for (LaneUnderTest.LanePin pin : pins) {
            try {
                pin.close();
            } catch (AssertionError | RuntimeException failure) {
                if (unclosed == null) unclosed = new AssertionError("a lane pin did not close cleanly", failure);
                else unclosed.addSuppressed(failure);
            }
        }
        pins.clear();
        DspDiagnostics.clear();
        InferenceSession.setDynamicShapePlanEnabled(true);
        if (unclosed != null) throw unclosed;
    }

    // ───────────────────────── shared graph/lane plumbing ─────────────────────────

    /**
     * Pass-through ({@code identity}) -> deterministic special-function op
     * ({@code lgamma}, chosen because it is numerically simple, defined on the positive inputs this
     * suite always feeds it, and -- being a special function rather than a bulk elementwise/linear-
     * algebra primitive -- is a realistic candidate for a lane's {@code NativeSlotRegion} SUPPLY path
     * on backends whose {@code ExprOp}/{@code TensorOp} tables target elementwise/matmul-shaped
     * coverage) -> a final {@code identity} named {@code "out"}. Every stage stays FLOAT32, the one
     * storage type every delegation lane computes exactly: OpenVINO declines exact HALF and DOUBLE
     * storage and oneDNN Graph computes only FLOAT32 bodies, so any other dtype keeps the island off
     * those lanes. Per-dtype lane coverage lives in KernelSpecLaneRowParityTest. A same-dtype chain
     * is also the configuration an engine can in-place onto the bound input.
     */
    private static void buildDeterministicIslandGraph(SameDiff sd, long[] shape) {
        SDVariable x = sd.placeHolder("x", DataType.FLOAT, shape);
        SDVariable passThrough = sd.identity("pass_through", x);
        SDVariable supply = sd.math().lgamma("supply", passThrough);
        sd.identity("out", supply);
    }

    /**
     * The island the deterministic contracts run on {@code lane}: the pass-through / special-function island
     * above for every lane that can carry a native region, the pass-through / {@code sqrt} / pass-through island
     * for OpenVINO, and for oneDNN Graph one op on its list. Neither of those two runs a native region
     * (ADR-0184), so {@code lgamma} is off their lists (the OpenVINO opset has no lgamma op, and strict ONEDNN
     * fails closed on it); {@code sqrt} is a listed, exactly rounded vendor op that rewrites every element of the
     * positive inputs this suite feeds, so a write into the caller's bound input buffer, or a stale replayed
     * output, changes bytes the contracts read.
     */
    private static void buildIslandGraph(SameDiff sd, long[] shape, LaneUnderTest lane) {
        if (lane == LaneUnderTest.OPENVINO) {
            buildOpenVinoIslandGraph(sd, shape);
            return;
        }
        if (lane != LaneUnderTest.ONEDNN_GRAPH) {
            buildDeterministicIslandGraph(sd, shape);
            return;
        }
        SDVariable x = sd.placeHolder("x", DataType.FLOAT, shape);
        sd.math().sqrt("out", x);
    }

    /**
     * {@link #buildDeterministicIslandGraph}'s chain with {@code sqrt} where it has {@code lgamma}: a
     * pass-through ({@code identity}) of the caller's placeholder, then {@code sqrt} (OpenVINO
     * {@code v0::Sqrt}, which the lane lists and which rounds exactly as native's does), then a final
     * {@code identity} named {@code "out"}. The chain is the same-dtype configuration an engine can in-place
     * onto the bound input.
     */
    private static void buildOpenVinoIslandGraph(SameDiff sd, long[] shape) {
        SDVariable x = sd.placeHolder("x", DataType.FLOAT, shape);
        SDVariable passThrough = sd.identity("pass_through", x);
        SDVariable listed = sd.math().sqrt("supply", passThrough);
        sd.identity("out", listed);
    }

    /**
     * The pure pass-through island of {@link #passThroughIslandReturnsTheCurrentCallsValues}: placeholder ->
     * identity -> {@code assign(pass, pass)} for every lane but oneDNN Graph. For oneDNN Graph it is
     * one listed op that returns its input bit for bit on the positive inputs this suite feeds ({@code abs}):
     * whether a forward is a copy on that lane is a measured vendor fact
     * ({@code OneDnnGraphNarrowFloatCopyParityTest}), not a runtime contract.
     */
    private static void buildPassThroughIslandGraph(SameDiff sd, long[] shape, LaneUnderTest lane) {
        SDVariable x = sd.placeHolder("x", DataType.FLOAT, shape);
        if (lane == LaneUnderTest.ONEDNN_GRAPH) {
            sd.math().abs("out", x);
            return;
        }
        SDVariable passThrough = sd.identity("pass_through", x);
        sd.assign("out", passThrough, passThrough);
    }

    /**
     * Same pass-through shape as {@link #buildDeterministicIslandGraph}, but the op
     * is {@code dropout}: input-dependent (so it still chains from the pass-through, unlike a fixed-shape
     * {@code SDRandom} builder) AND stateful, making it the RNG analog of the random ops the task
     * names ({@code random_poisson}, random uniform/normal, dropout).
     */
    private static void buildRandomIslandGraph(SameDiff sd, long[] shape) {
        SDVariable x = sd.placeHolder("x", DataType.FLOAT, shape);
        SDVariable passThrough = sd.identity("pass_through", x);
        SDVariable supply = sd.nn().dropout("supply", passThrough, true, 0.5);
        sd.identity("out", supply);
    }

    /** The coordinator-named counter-based random row set for the RNG-rebinding contract below
     *  ({@link #rngRebindingHoldsAcrossRandomFamily}): {@code dropout} (already covered by
     *  {@link #buildRandomIslandGraph(SameDiff, long[])} above, kept byte-for-byte identical here),
     *  plus {@code random_uniform} and {@code random_poisson}. */
    private enum RandomIslandOp { DROPOUT, RANDOM_UNIFORM, RANDOM_POISSON }

    /**
     * Same pass-through shape as {@link #buildRandomIslandGraph(SameDiff, long[])}, generalized
     * over {@code op}. {@code RANDOM_UNIFORM}/{@code RANDOM_POISSON} are fixed-shape generators
     * (unlike {@code dropout}, which is input-dependent), so each is combined with the
     * pass-through by a plain add -- the SAME island topology (pass-through, then one random
     * op feeding "out") with the RNG draw still load-bearing in the output rather than
     * a disconnected side effect a dead-code-eliminating compiler could drop.
     */
    private static void buildRandomIslandGraph(SameDiff sd, long[] shape, RandomIslandOp op) {
        if (op == RandomIslandOp.DROPOUT) {
            buildRandomIslandGraph(sd, shape);
            return;
        }
        SDVariable x = sd.placeHolder("x", DataType.FLOAT, shape);
        SDVariable passThrough = sd.identity("pass_through", x);
        SDVariable draw = op == RandomIslandOp.RANDOM_POISSON
                ? sd.random().poisson("supply", 1.5, DataType.FLOAT, shape)
                : sd.random().uniform("supply", 0.0, 1.0, DataType.FLOAT, shape);
        sd.identity("out", passThrough.add(draw));
    }

    private static Stream<Arguments> delegationLanesByRandomOp() {
        List<Arguments> cases = new ArrayList<>();
        for (LaneUnderTest lane : randomStateLanes().collect(Collectors.toList())) {
            for (RandomIslandOp op : RandomIslandOp.values()) cases.add(Arguments.of(lane, op));
        }
        return cases.stream();
    }

    /** The LOWERING lanes (as opposed to the delegation lanes above): backends that compile their
     *  own executable program from the central KernelSpec tables rather than splicing a vendor SDK
     *  graph, and whose RUNTIME_STATE staging now runs through the one shared
     *  {@code kernelspec::RuntimeStateStaging} object (RuntimeStateStaging.h) --
     *  {@code MlirCpuGraphBackend::executeSegment}'s CPU-MLIR JIT, and MLX's own generated-dispatch
     *  path ({@code MlxIRBuilder::buildGraph} / {@code MlxGraphBackend::executeSegment}, distinct
     *  from the {@code NativeSlotRegion} SUPPLY splice {@link #delegationLanesByRandomOp} already
     *  exercises for MLX). */
    private static Stream<Arguments> loweringLanesByRandomOp() {
        List<Arguments> cases = new ArrayList<>();
        for (LaneUnderTest lane : new LaneUnderTest[] {LaneUnderTest.CPU_MLIR, LaneUnderTest.MLX}) {
            for (RandomIslandOp op : RandomIslandOp.values()) cases.add(Arguments.of(lane, op));
        }
        return cases.stream();
    }

    /** Forces the DSP compiler down {@code lane} exactly the way every sibling lane-parity test
     *  does (see {@link LaneUnderTest.RanInLaneStrategy}): an explicit, exclusive mode for a
     *  {@code FORCED_MODE_AUDIT} lane, or {@code AUTO} for an {@code AUTO_MODE_TAGGED_AUDIT} lane, which is pinned
     *  here, before the first compiling call ({@link LaneUnderTest#pinBeforeFirstCompile}), so no other backend's
     *  admission ever runs on, or decides, the graph. Call it after the graph is built. The pin is closed after the
     *  test ({@link #resetDiagnosticsAndDsp}). */
    private void forceLane(SameDiff sd, LaneUnderTest lane) {
        sd.setGraphExecutionMode(lane.mode);
        sd.setDspAutoCompileEnabled(true);
        sd.setDspNativeAutoCompileEnabled(true);
        pins.add(lane.pinBeforeFirstCompile(sd, "DelegationLaneRuntimeContract/" + lane.name()));
    }

    /** The decline proof. Runs AFTER the first {@code sd.output(...)} call compiles the plan ({@code selectForPlan}
     *  requires an already-compiled {@code DspHandle}); the lane was pinned before that call ({@link #forceLane}).
     *  A segment the lane declined fails here with the lane's own reason. */
    private static void assertLaneAdmitted(SameDiff sd, LaneUnderTest lane, String context) {
        List<String> declines = lane.selectForPlan(sd.dsp(), context);
        assertTrue(declines.isEmpty(), context + ": lane " + lane.name() + " declined admission: " + declines);
    }

    /** Byte-exact snapshot of {@code array}'s CURRENT contents, independent of order/view, for
     *  proving a buffer was or was not written to between two points in time. */
    private static byte[] rawBytesOf(INDArray array) {
        try (INDArray dense = array.dup('c')) {
            ByteBuffer bytes = dense.data().asNio().asReadOnlyBuffer();
            bytes.rewind();
            byte[] out = new byte[bytes.remaining()];
            bytes.get(out);
            return out;
        }
    }

    /** Exact per-element bit pattern of {@code array} (not a float-tolerance compare) -- the same
     *  technique {@code RandomFamilyRawBitParityTest#rawBitSignature} uses, duplicated here rather
     *  than shared because that method is {@code private} to its own class. */
    private static long[] rawBitSignature(INDArray array) {
        int length = Math.toIntExact(array.length());
        long[] out = new long[length];
        if (length == 0) return out;
        DataType dt = array.dataType();
        try (INDArray dense = array.dup('c')) {
            ByteBuffer bytes = dense.data().asNio();
            int width = dt.width();
            for (int i = 0; i < length; i++) {
                int offset = Math.multiplyExact(i, width);
                switch (width) {
                    case 1: out[i] = bytes.get(offset) & 0xffL; break;
                    case 2: out[i] = bytes.getShort(offset) & 0xffffL; break;
                    case 4: out[i] = bytes.getInt(offset) & 0xffffffffL; break;
                    case 8: out[i] = bytes.getLong(offset); break;
                    default: throw new IllegalArgumentException("Unsupported signature storage width " + width);
                }
            }
        }
        return out;
    }

    // ───────────────────────── Contract 1: caller inputs unchanged ─────────────────────────

    /**
     * After an island containing a pass-through and one op (a SUPPLY-candidate native region on the
     * lanes that carry one, the lane's own listed op on OpenVINO and oneDNN Graph), the
     * caller's own input {@code INDArray} object (the one object instance fed into {@code x}, not a
     * copy) must be byte-identical both after the first (compiling) call and after a REPLAY call.
     * Stands directly over the OpenVINO zero-copy Parameter in-placing hazard
     * ({@code OpenVinoGraphBackend::executeSegment} binds the caller's host buffers directly).
     */
    @ParameterizedTest(name = "{0}")
    @MethodSource("delegationLanes")
    void callerInputBufferByteIdenticalAfterIslandExecution(LaneUnderTest lane) {
        lane.requireRunnable();
        long[] shape = {3, 4};
        try (SameDiff sd = SameDiff.create()) {
            buildIslandGraph(sd, shape, lane);
            forceLane(sd, lane);
            INDArray x = Nd4j.rand(DataType.FLOAT, shape).addi(0.5);
            byte[] beforeBytes = rawBytesOf(x);
            Map<String, INDArray> feeds = Collections.singletonMap("x", x);
            String context = "DelegationLaneRuntimeContract/" + lane.name() + "/callerInputUnchanged";

            sd.output(feeds, "out").get("out");
            assertLaneAdmitted(sd, lane, context);
            assertArrayEquals(beforeBytes, rawBytesOf(x),
                    context + ": caller input buffer 'x' changed after the first call through the "
                            + "island (pass-through -> op)");

            // A second (replayed) call through the now-pinned/compiled plan must not corrupt it either.
            sd.output(feeds, "out").get("out");
            assertArrayEquals(beforeBytes, rawBytesOf(x),
                    context + ": caller input buffer 'x' changed after a REPLAY call through the island");
        }
    }

    // ───────────────────────── Contract 2: outputs never alias inputs observably ─────────────────────────

    /**
     * Even though the island's pass-through -> op chain preserves shape and dtype end to end
     * (exactly the configuration that would let an engine try to in-place the op's output
     * onto a bound input), the output must still match an independent native/eager oracle.
     */
    @ParameterizedTest(name = "{0}")
    @MethodSource("delegationLanes")
    void outputsAreCorrectEvenWhenShapesAllowInPlacing(LaneUnderTest lane) {
        lane.requireRunnable();
        long[] shape = {3, 4};
        INDArray x = Nd4j.rand(DataType.FLOAT, shape).addi(0.5);
        String context = "DelegationLaneRuntimeContract/" + lane.name() + "/outputsCorrect";

        INDArray oracle;
        boolean previousDsp = InferenceSession.isDynamicShapePlanEnabled();
        try (SameDiff ref = SameDiff.create()) {
            InferenceSession.setDynamicShapePlanEnabled(false);
            buildIslandGraph(ref, shape, lane);
            oracle = ref.output(Collections.singletonMap("x", x.dup()), "out").get("out").dup();
        } finally {
            InferenceSession.setDynamicShapePlanEnabled(previousDsp);
        }

        try (SameDiff sd = SameDiff.create()) {
            buildIslandGraph(sd, shape, lane);
            forceLane(sd, lane);
            Map<String, INDArray> feeds = Collections.singletonMap("x", x.dup());
            INDArray actual = sd.output(feeds, "out").get("out");
            assertLaneAdmitted(sd, lane, context);
            KernelCatalogComparison.assertBitExact(context + ": lane output must match the native/eager oracle",
                    oracle, actual);
        }
    }

    // ───────────────────────── Contract 3: RNG exactly once per logical execution ─────────────────────────

    /**
     * A random op (dropout) inside an island gives the same draws as eager native for the same seed
     * (ADR-0126), two consecutive reseeded calls are identical, and a call without a reseed draws
     * fresh values. Mechanism-agnostic: this holds whether {@code dropout} lands in the lane's own
     * fused path or a {@code NativeSlotRegion} SUPPLY splice.
     *
     * <p>Holds for {@code OPENVINO} too: per {@code ADRs/0126 - Random state in SameDiff
     * execution.md}, the dropout row the lane hosts is compiled by the lane and draws from its
     * runtime-state operand, which {@code OpenVinoGraphBackend::executeSegment} stages from the live
     * generator ({@code kernelspec::RuntimeStateStaging}) before every {@code request.infer()} and
     * commits after it, the same contract ACL/MLX already satisfy. oneDNN Graph is absent: it lists
     * no random op.
     */
    @ParameterizedTest(name = "{0}")
    @MethodSource("randomStateLanes")
    void rngDrawsExactlyOncePerLogicalExecutionAndMatchesNativeSequence(LaneUnderTest lane) {
        lane.requireRunnable();
        long[] shape = {4, 4};
        long seed = 90210L;
        INDArray x = Nd4j.ones(DataType.FLOAT, shape);
        Map<String, INDArray> feeds = Collections.singletonMap("x", x);
        String context = "DelegationLaneRuntimeContract/" + lane.name() + "/rngOnce";

        INDArray nativeOracle;
        boolean previousDsp = InferenceSession.isDynamicShapePlanEnabled();
        try (SameDiff ref = SameDiff.create()) {
            InferenceSession.setDynamicShapePlanEnabled(false);
            buildRandomIslandGraph(ref, shape);
            Nd4j.getRandom().setSeed(seed);
            nativeOracle = ref.output(feeds, "out").get("out").dup();
        } finally {
            InferenceSession.setDynamicShapePlanEnabled(previousDsp);
        }

        try (SameDiff sd = SameDiff.create()) {
            buildRandomIslandGraph(sd, shape);
            forceLane(sd, lane);

            Nd4j.getRandom().setSeed(seed);
            INDArray first = sd.output(feeds, "out").get("out").dup();
            assertLaneAdmitted(sd, lane, context);

            assertArrayEquals(rawBitSignature(nativeOracle), rawBitSignature(first),
                    context + ": lane draws must match the native/eager sequence for the same seed (ADR-0126)");

            Nd4j.getRandom().setSeed(seed);
            INDArray reseeded = sd.output(feeds, "out").get("out").dup();
            assertArrayEquals(rawBitSignature(first), rawBitSignature(reseeded),
                    context + ": reseeding with the same value must reproduce the exact same draws");

            INDArray advanced = sd.output(feeds, "out").get("out").dup();
            assertFalse(Arrays.equals(rawBitSignature(reseeded), rawBitSignature(advanced)),
                    context + ": a call without reseeding must advance the generator and draw fresh "
                            + "values (a generator bound once at compile time, or a NativeSlotRegion with an "
                            + "unbound/default-seeded generator, would instead repeat, or draw unrelated "
                            + "to, the caller's seeded sequence)");
        }
    }

    /**
     * {@link #rngDrawsExactlyOncePerLogicalExecutionAndMatchesNativeSequence}'s own contract,
     * generalized across the coordinator-named counter-based random row set ({@code random_uniform},
     * {@code random_poisson}, {@code dropout}) instead of {@code dropout} alone: "generators bound at
     * compile time" is a property of the runtime-state binding every counter-based RNG row shares
     * (central runtimeStateBytes per execution, staged and committed after success), not of one op.
     * Mirrors that method's exact compile-and-seed / pin / reseed-replay sequencing, then adds the
     * seed-CHANGE step the coordinator's refinement asks for directly: two executions of the SAME
     * already-compiled plan, with {@code Nd4j.getRandom().setSeed(...)} changed between them, each
     * diffed bit-for-bit against its own independent native/eager execution at that same seed -- a
     * generator a lane bound once at compile time (rather than rebinding it from the caller's RNG
     * state on every logical execution) would fail the SECOND comparison even while the first still
     * passes.
     *
     * <p>Holds for {@code OPENVINO} too, for the same reason as
     * {@link #rngDrawsExactlyOncePerLogicalExecutionAndMatchesNativeSequence}'s own doc comment: a
     * random row the lane hosts draws from a runtime-state operand staged from the live generator on
     * every execution (see {@code ADRs/0126}). The same holds for {@code random_poisson}
     * on OpenVINO: its program's Knuth limit {@code exp(-lambda)} reaches {@code OpenVINO v0::Exp}, which the list
     * admits unconditionally, so the lane hosts that draw too, and the plan's draws are the native sampler's at both
     * seeds: the generator rebinds from the caller's state on every execution of the plan, whichever lane runs it.
     */
    @ParameterizedTest(name = "{0}/{1}")
    @MethodSource("delegationLanesByRandomOp")
    void rngRebindingHoldsAcrossRandomFamily(LaneUnderTest lane, RandomIslandOp op) {
        lane.requireRunnable();
        long[] shape = {4, 4};
        long firstSeed = 90210L;
        long secondSeed = firstSeed + 1;
        INDArray x = Nd4j.ones(DataType.FLOAT, shape);
        Map<String, INDArray> feeds = Collections.singletonMap("x", x);
        String context = "DelegationLaneRuntimeContract/" + lane.name() + "/" + op + "/rngRebinding";

        INDArray nativeFirst = nativeOracleAt(shape, op, feeds, firstSeed);

        try (SameDiff sd = SameDiff.create()) {
            buildRandomIslandGraph(sd, shape, op);
            forceLane(sd, lane);

            Nd4j.getRandom().setSeed(firstSeed);
            INDArray first = sd.output(feeds, "out").get("out").dup();
            assertLaneAdmitted(sd, lane, context);

            assertArrayEquals(rawBitSignature(nativeFirst), rawBitSignature(first),
                    context + ": lane draws must match the native/eager sequence for the same seed (ADR-0126)");

            // The rebinding contract itself: changing the seed and running the SAME already-compiled,
            // already-pinned plan a second time must reflect the NEW seed, not whatever generator the
            // plan bound once at compile time.
            INDArray nativeSecond = nativeOracleAt(shape, op, feeds, secondSeed);
            Nd4j.getRandom().setSeed(secondSeed);
            INDArray second = sd.output(feeds, "out").get("out").dup();
            assertArrayEquals(rawBitSignature(nativeSecond), rawBitSignature(second),
                    context + ": the SECOND compiled execution after a seed change must match native's "
                            + "SECOND execution bit-for-bit -- a generator bound once at compile time "
                            + "instead of the live generator staged per execution would repeat the "
                            + "first seed's sequence, or draw values unrelated to either seed");
        }
    }

    /** {@code op}'s eager/native output at `seed`, independent of any compiled DSP plan -- the same
     *  DSP-disabled oracle pattern {@link #rngDrawsExactlyOncePerLogicalExecutionAndMatchesNativeSequence}
     *  already uses, factored out so {@link #rngRebindingHoldsAcrossRandomFamily} can call it twice
     *  (once per seed) without duplicating the try/finally DSP-toggle dance. */
    private static INDArray nativeOracleAt(long[] shape, RandomIslandOp op, Map<String, INDArray> feeds, long seed) {
        boolean previousDsp = InferenceSession.isDynamicShapePlanEnabled();
        try (SameDiff ref = SameDiff.create()) {
            InferenceSession.setDynamicShapePlanEnabled(false);
            buildRandomIslandGraph(ref, shape, op);
            Nd4j.getRandom().setSeed(seed);
            return ref.output(feeds, "out").get("out").dup();
        } finally {
            InferenceSession.setDynamicShapePlanEnabled(previousDsp);
        }
    }

    /**
     * {@link #rngRebindingHoldsAcrossRandomFamily}'s own mechanics (compile-and-seed / pin /
     * reseed-replay, each diffed bit-for-bit against an independent native/eager oracle at that
     * same seed), generalized to the LOWERING lanes ({@link #loweringLanesByRandomOp}) instead of
     * the delegation lanes: CPU-MLIR's and MLX's own generated-dispatch execution paths
     * ({@code MlirCpuGraphBackend::executeSegment}, {@code MlxIRBuilder::buildGraph} /
     * {@code MlxGraphBackend::executeSegment}), which now stage every RUNTIME_STATE operand through
     * the one shared {@code kernelspec::RuntimeStateStaging} object (RuntimeStateStaging.h) instead
     * of each backend's own hand-copied staging policy. A lane that bound its staged generator once
     * at compile time -- or, before centralization, a hand-copied staging loop that advanced the
     * wrong copy, or the wrong number of times, for a multi-operand draw -- instead of rebinding
     * fresh from the caller's live generator on every logical execution would fail the SECOND
     * comparison below even while the first still passes.
     */
    @ParameterizedTest(name = "{0}/{1}")
    @MethodSource("loweringLanesByRandomOp")
    void rngRebindingHoldsAcrossRandomFamilyLoweringLane(LaneUnderTest lane, RandomIslandOp op) {
        lane.requireRunnable();
        long[] shape = {4, 4};
        long firstSeed = 90210L;
        long secondSeed = firstSeed + 1;
        INDArray x = Nd4j.ones(DataType.FLOAT, shape);
        Map<String, INDArray> feeds = Collections.singletonMap("x", x);
        String context = "DelegationLaneRuntimeContract/" + lane.name() + "/" + op + "/rngRebindingLowering";

        INDArray nativeFirst = nativeOracleAt(shape, op, feeds, firstSeed);

        try (SameDiff sd = SameDiff.create()) {
            buildRandomIslandGraph(sd, shape, op);
            forceLane(sd, lane);

            Nd4j.getRandom().setSeed(firstSeed);
            INDArray first = sd.output(feeds, "out").get("out").dup();
            assertLaneAdmitted(sd, lane, context);

            assertArrayEquals(rawBitSignature(nativeFirst), rawBitSignature(first),
                    context + ": lane draws must match the native/eager sequence for the same seed (ADR-0126)");

            // The rebinding contract itself: changing the seed and running the SAME already-compiled,
            // already-pinned plan a second time must reflect the NEW seed, not whatever generator state
            // the lane's RuntimeStateStaging bound (and the backend committed) on the FIRST execution.
            INDArray nativeSecond = nativeOracleAt(shape, op, feeds, secondSeed);
            Nd4j.getRandom().setSeed(secondSeed);
            INDArray second = sd.output(feeds, "out").get("out").dup();
            assertArrayEquals(rawBitSignature(nativeSecond), rawBitSignature(second),
                    context + ": the SECOND compiled execution after a seed change must match native's "
                            + "SECOND execution bit-for-bit -- a staged generator bound once instead of "
                            + "rebinding from the live generator on every execution would repeat the "
                            + "first seed's sequence, or draw values unrelated to either seed");
        }
    }

    // ───────────────────────── Contract 4: retry/re-infer idempotence ─────────────────────────

    /**
     * Where a lane has a known forced-double-execution self-check, forcing it must not change
     * outputs or leave the caller's input corrupted. On the current tree the only such path found by
     * grep (see the coordinator report) is OpenVINO's VERIFY diagnostic
     * ({@code OpenVinoGraphBackend::executeSegment}), which re-runs {@code infer()} on a fresh
     * {@code InferRequest} and logs {@code "... input[i] across infer WRITTEN"} if a plugin in-places
     * onto a bound input -- enabled here via {@code -Dnd4j.dsp.diagnostics=VERIFY} /
     * {@link DspDiagnostics#scope(int)}. OneDNN Graph / ARM ACL / MLX / NNAPI have no production
     * retry or re-infer path on this tree (confirmed by grep across each backend's {@code .cpp}); for
     * those lanes this test falls back to the general replay-idempotence baseline (run the
     * already-compiled plan twice, same result both times) instead of inventing a forcing hook that
     * does not exist in production.
     */
    @ParameterizedTest(name = "{0}")
    @MethodSource("delegationLanes")
    void retryOrReinferPathDoesNotChangeOutputsOrRngState(LaneUnderTest lane) {
        lane.requireRunnable();
        long[] shape = {3, 4};
        INDArray x = Nd4j.rand(DataType.FLOAT, shape).addi(0.5);
        String context = "DelegationLaneRuntimeContract/" + lane.name() + "/retryIdempotence";

        INDArray baselineOut;
        byte[] baselineInputBytes;
        try (SameDiff sd = SameDiff.create()) {
            buildIslandGraph(sd, shape, lane);
            forceLane(sd, lane);
            Map<String, INDArray> feeds = Collections.singletonMap("x", x);
            baselineOut = sd.output(feeds, "out").get("out").dup();
            assertLaneAdmitted(sd, lane, context + "/baseline");
            baselineInputBytes = rawBytesOf(x);
        }

        DspDiagnostics.clear();
        try (DspDiagnostics.Scope scope = lane == LaneUnderTest.OPENVINO
                ? DspDiagnostics.scope(DspDiagnostics.VERIFY) : null) {
            if (scope != null) {
                DspDiagnostics.setLevel(DspDiagnostics.LEVEL_FULL);
            }
            try (SameDiff sd = SameDiff.create()) {
                buildIslandGraph(sd, shape, lane);
                forceLane(sd, lane);
                Map<String, INDArray> feeds = Collections.singletonMap("x", x);

                INDArray forcedOut = sd.output(feeds, "out").get("out").dup();
                assertLaneAdmitted(sd, lane, context + "/forced");
                INDArray replayOut = sd.output(feeds, "out").get("out").dup();

                KernelCatalogComparison.assertBitExact(
                        context + ": forcing the lane's retry/re-infer self-check changed the output",
                        baselineOut, forcedOut);
                KernelCatalogComparison.assertBitExact(
                        context + ": a second replay of the same compiled plan changed the output",
                        forcedOut, replayOut);
                assertArrayEquals(baselineInputBytes, rawBytesOf(x),
                        context + ": forcing the retry/re-infer path corrupted the caller's input buffer");

                if (lane == LaneUnderTest.OPENVINO) {
                    String json = DspDiagnostics.getJsonReport();
                    if (json != null && json.contains("across infer") && json.contains("WRITTEN")) {
                        fail(context + ": VERIFY diagnostic reported an input WRITTEN across a re-run "
                                + "infer() -- the plugin in-placed onto a bound input");
                    }
                }
            }
        }
    }

    // ───────────────────────── Contract 5: fresh results after mutating inputs ─────────────────────────

    /**
     * Mutating the SAME caller-owned input buffer in place (new values, same {@code INDArray}
     * object, no graph rebuild) and replaying through the already-compiled plan must produce output
     * that reflects the new values -- never a stale cached/replayed result.
     */
    @ParameterizedTest(name = "{0}")
    @MethodSource("delegationLanes")
    void replayAfterMutatingTheSameInputBufferProducesFreshCorrectResults(LaneUnderTest lane) {
        lane.requireRunnable();
        long[] shape = {3, 4};
        String context = "DelegationLaneRuntimeContract/" + lane.name() + "/freshOnMutate";

        try (SameDiff sd = SameDiff.create()) {
            buildIslandGraph(sd, shape, lane);
            forceLane(sd, lane);
            INDArray x = Nd4j.rand(DataType.FLOAT, shape).addi(0.5);
            Map<String, INDArray> feeds = Collections.singletonMap("x", x);

            INDArray first = sd.output(feeds, "out").get("out").dup();
            assertLaneAdmitted(sd, lane, context);

            INDArray newValues = Nd4j.rand(DataType.FLOAT, shape).addi(0.5);
            x.assign(newValues);

            INDArray second = sd.output(feeds, "out").get("out").dup();

            INDArray oracle;
            boolean previousDsp = InferenceSession.isDynamicShapePlanEnabled();
            try (SameDiff ref = SameDiff.create()) {
                InferenceSession.setDynamicShapePlanEnabled(false);
                buildIslandGraph(ref, shape, lane);
                oracle = ref.output(Collections.singletonMap("x", newValues.dup()), "out").get("out").dup();
            } finally {
                InferenceSession.setDynamicShapePlanEnabled(previousDsp);
            }

            KernelCatalogComparison.assertBitExact(
                    context + ": a replay after mutating the caller's buffer in place must reflect the "
                            + "NEW values, not a stale cached/replayed output",
                    oracle, second);
            assertFalse(Arrays.equals(first.dup('c').data().asDouble(), second.dup('c').data().asDouble()),
                    context + ": the second replay's output must differ from the first now that the "
                            + "input changed");
        }
    }

    // ───────────────────────── Contract 6: a pure pass-through island stays live ─────────────────────────

    /**
     * Placeholder -> identity -> {@code assign(pass, pass)}: an island that an engine's own optimizer
     * may collapse to a Parameter -> Result forward. OpenVINO's CPU plugin then re-points the Result
     * at the Parameter's storage instead of writing through the output tensor the backend bound, so
     * the caller-bound output kept the warmup call's result (iteration-1 data on every later call).
     * Every call after the compiling one feeds a freshly allocated input and must return exactly that
     * call's values. {@code assign} carries no identity/view trait, so DSP's own identity-alias path
     * never touches its output: a stale result here is the lane runtime's.
     */
    @ParameterizedTest(name = "{0}")
    @MethodSource("delegationLanes")
    void passThroughIslandReturnsTheCurrentCallsValues(LaneUnderTest lane) {
        lane.requireRunnable();
        long[] shape = {3, 4};
        String context = "DelegationLaneRuntimeContract/" + lane.name() + "/passThroughLive";

        try (SameDiff sd = SameDiff.create()) {
            buildPassThroughIslandGraph(sd, shape, lane);
            forceLane(sd, lane);

            INDArray warmup = Nd4j.rand(DataType.FLOAT, shape).addi(0.5);
            sd.output(Collections.singletonMap("x", warmup), "out").get("out");
            assertLaneAdmitted(sd, lane, context);

            for (int call = 2; call <= 5; call++) {
                INDArray input = Nd4j.rand(DataType.FLOAT, shape).addi(call);
                INDArray out = sd.output(Collections.singletonMap("x", input), "out").get("out");
                assertArrayEquals(rawBytesOf(input), rawBytesOf(out),
                        context + ": call " + call + " returned values other than its own input -- the "
                                + "lane served an earlier call's result for a pass-through island");
            }
        }
    }
}
