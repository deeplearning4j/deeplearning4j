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
package org.eclipse.deeplearning4j.optraits;

import org.eclipse.deeplearning4j.nd4j.autodiff.samediff.OpTraits;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.linalg.BaseNd4jTestWithBackends;
import org.nd4j.linalg.api.buffer.DataBuffer;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.CustomOpDescriptor;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.api.ops.impl.transforms.custom.FusedElementwiseChain;
import org.nd4j.linalg.api.shape.Shape;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.factory.Nd4jBackend;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.TreeSet;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * The contract of {@code OP_TRAIT_UNARY_ELEMENTWISE} ({@code libnd4j/include/ops/declarable/OpDescriptor.h}),
 * checked on every registered op that declares it.
 *
 * <p>The header gives the trait no written definition, so the consumers' own reads are the contract. An op that
 * declares it states, for its descriptor and its shape function:
 * <ol>
 *   <li><b>R1</b> - exactly one output;</li>
 *   <li><b>R2</b> - exactly one required data input (the descriptor's input count is the op's minimum); any further
 *       operand is an optional scalar parameter, never data read at the output's coordinate, or the op is a
 *       documented exception ({@link #ARITY_EXCEPTIONS});</li>
 *   <li><b>R3</b> - the shape function maps input 0's shape to the output's;</li>
 *   <li><b>R4</b> - output element {@code i} is a function of input 0's element {@code i} alone. An op that reads a
 *       neighbour says so with {@code OP_TRAIT_OFFSET_READ}, which the consumers veto on.</li>
 * </ol>
 *
 * <p>What reads the trait, and so what an op that over-claims it breaks:
 * <ul>
 *   <li>{@code FusionPass.cpp}'s {@code isElementwiseSlot} admits a slot to a fused elementwise run (Pass 1 head,
 *       {@code canChainAfter}, {@code extendElementwiseChain}) and {@code enableChainInPlace} flags the member to
 *       overwrite its predecessor's output, on the trait plus a one-output check; the output's shape is judged from
 *       retained shape facts only once they exist, so an op whose output is not input 0's shape can be chained or
 *       flagged first;</li>
 *   <li>{@code NativePlanCompiler.cpp}'s in-place buffer-aliasing step (5b) aliases a one-input op's output onto its
 *       input and extends the input's lifetime to the output's last consumer, without a shape or output-count check
 *       of its own, so an op that reads one element after another has been overwritten reads garbage;</li>
 *   <li>{@code KernelSpec} categories ({@code kernelCategoryTrait}) map a per-element category to the trait.</li>
 * </ul>
 *
 * <p>The sweep below is parameterised: one case per backend the run loaded and per registered op that carries the
 * bit, so a report names the backend and the offender. R3 is probed through the native shape function
 * ({@code DynamicCustomOp#calculateOutputShape}) with floating, integral and boolean inputs of two ranks. R4 is
 * probed by running the op on an input and on a copy that differs in one element: every output element but that
 * one must come out bit-identical unless the op declares {@code OP_TRAIT_OFFSET_READ}, and two controls pin that
 * the probe does see a neighbour read ({@code pre_emphasis}) and a same-position map ({@code a_weighting},
 * {@code relu}). An op no probe dtype is accepted for fails by name (nothing is skipped), and an op that needs
 * arguments to answer or to run lists them in {@link #PROBE_ARGS}.
 */
@DisplayName("OP_TRAIT_UNARY_ELEMENTWISE contract: one required input, one output laid out like it, each element "
        + "a function of its own input element")
public class UnaryElementwiseTraitContractTest extends BaseNd4jTestWithBackends {

    // ── Trait bits — keep 1:1 with OpDescriptor.h ───────────────────────────────
    private static final long UNARY_ELEMENTWISE = 1L << 0;
    private static final long TERNARY_ELEMENTWISE = 1L << 2;
    private static final long FULLY_WRITING = 1L << 6;
    private static final long OFFSET_READ = 1L << 39;

    /** The dtypes a probe input is tried in, in order; the first one the op accepts decides. */
    private static final DataType[] PROBE_TYPES = {
            DataType.FLOAT, DataType.DOUBLE, DataType.HALF, DataType.INT, DataType.LONG, DataType.BOOL};

    /** Two ranks and no extent shared by two axes, so a transposed or merged axis shows. */
    private static final long[][] PROBE_SHAPES = {{3, 5}, {2, 3, 4}};

    /**
     * A documented exception to R1/R2: the declared arity it excuses, and why the op is still a same-position map
     * of its one data input. An exception is looked up by the op's registered name or by any alias of it (an alias
     * shares the descriptor and so its hash).
     */
    static final class ArityExcuse {
        final int declaredInputs;
        final int declaredOutputs;
        final String reason;

        ArityExcuse(int declaredInputs, int declaredOutputs, String reason) {
            this.declaredInputs = declaredInputs;
            this.declaredOutputs = declaredOutputs;
            this.reason = reason;
        }
    }

    /**
     * Every registered UNARY_ELEMENTWISE op whose descriptor is not "one required input, one output", or whose wired
     * arity is more than that one input. An entry pinning an arity other than (1, 1) excuses that declaration, and a
     * changed declaration fails {@link #testDeclaresOneRequiredInputAndOneOutput} so it is looked at again. An entry
     * pinning (1, 1) excuses nothing, since the sweep requires that arity of every op: it documents a wired arity the
     * descriptor does not fix and no test observes. Every entry is checked to still be registered, to still carry the
     * trait and to give a reason, so an entry for an op that is gone or no longer claims the trait is removed.
     */
    static final Map<String, ArityExcuse> ARITY_EXCEPTIONS = arityExceptions();

    private static Map<String, ArityExcuse> arityExceptions() {
        Map<String, ArityExcuse> excuses = new LinkedHashMap<>();
        excuses.put("toggle_bits", new ArityExcuse(-1, -1,
                "variadic by declaration: it toggles the bits of each wired input into the output at the same index, so "
                        + "the map of input i is output i. canChainAfter and NativePlanCompiler's in-place alias (step "
                        + "5b) gate on the wired INPUT count (one input); extendElementwiseChain and enableChainInPlace "
                        + "put no bound on it and admit a slot on the trait plus the one-output check of "
                        + "isElementwiseSlot. This op publishes one output per wired input, so every consumer that reads "
                        + "the trait sees only the one-input one-output wiring, a plain unary map."));
        excuses.put("clipbyvalue", new ArityExcuse(-2, 1,
                "input 0 is the data; the bounds are two scalar operands wired as inputs 1 and 2 (the ONNX convention, "
                        + "read at element 0) or two tArgs, so the descriptor does not fix the wired arity. The bounds "
                        + "are parameters, not data read at the output's coordinate."));
        excuses.put("fake_quant_with_min_max_vars", new ArityExcuse(1, 1,
                "min and max are scalar parameter operands wired as inputs 1 and 2 (read at element 0) or two tArgs; "
                        + "the per-channel form, whose bounds are read at the last-axis coordinate, is TERNARY instead. "
                        + "The pinned (1, 1) is what the sweep requires of every op, so this entry excuses nothing: the "
                        + "wired operands are documentation only, and no test observes the wired arity."));
        excuses.put("sgd_updater", new ArityExcuse(1, 1,
                "the learning rate is a scalar parameter operand wired as input 1 (the op requires a scalar) or a tArg. "
                        + "The pinned (1, 1) is what the sweep requires of every op, so this entry excuses nothing: the "
                        + "wired operand is documentation only, and no test observes the wired arity."));
        excuses.put("fused_elementwise_chain", new ArityExcuse(1, 1,
                "the one required input is the running value every member threads through input 0; the wired arity is "
                        + "1 + one secondary tensor per binary member (the iArgs name the members), each read at the "
                        + "position its member gives it. canChainAfter and NativePlanCompiler's in-place alias (step "
                        + "5b) gate on the wired input count, so a chain with secondary tensors is neither a member nor "
                        + "an alias there; extendElementwiseChain and enableChainInPlace put no bound on the input "
                        + "count. The pinned (1, 1) is what the sweep requires of every op, so this entry excuses "
                        + "nothing: the wired arity is documentation only, and no test observes it."));
        return excuses;
    }

    /** Arguments a probe passes an op whose shape function or body reads them. Keyed by lower-case registered name. */
    static final class ProbeArgs {
        final long[] iArgs;
        final Double[] tArgs;

        ProbeArgs(long[] iArgs, Double[] tArgs) {
            this.iArgs = iArgs;
            this.tArgs = tArgs;
        }
    }

    /**
     * The shape function of the first two reads an argument (the target dtype), and the body of the others rejects
     * zero arguments (the clip bounds, the quantization range, the learning rate, the code of the chain's one
     * member), so a probe cannot leave them out. Every other op is probed with as many zero arguments as its
     * descriptor requires. An alias of a listed op takes the entry of the op whose descriptor it shares.
     */
    static final Map<String, ProbeArgs> PROBE_ARGS = probeArgs();

    private static Map<String, ProbeArgs> probeArgs() {
        Map<String, ProbeArgs> args = new LinkedHashMap<>();
        args.put("cast", new ProbeArgs(new long[]{DataType.FLOAT.toInt()}, new Double[0]));
        args.put("cast_and_scale", new ProbeArgs(new long[]{DataType.FLOAT.toInt()}, new Double[]{1.0}));
        // bounds and range inside the span of the probe values, so the op clips on both sides
        args.put("clipbyvalue", new ProbeArgs(new long[0], new Double[]{2.0, 3.5}));
        args.put("fake_quant_with_min_max_vars", new ProbeArgs(new long[0], new Double[]{0.0, 6.0}));
        args.put("sgd_updater", new ProbeArgs(new long[0], new Double[]{0.5}));
        args.put("fused_elementwise_chain", new ProbeArgs(new long[]{FusedElementwiseChain.OP_TANH}, new Double[0]));
        return args;
    }

    @BeforeAll
    static void initNd4jBackend() {
        // The native op registry is only reachable once Nd4j backend discovery has run; force it so this class also
        // passes when run standalone in a fresh JVM.
        Nd4j.getBackend();
    }

    // ── Registry helpers ─────────────────────────────────────────────────────────

    private static Map<String, CustomOpDescriptor> registry() {
        Map<String, CustomOpDescriptor> all = Nd4j.getExecutioner().getCustomOperations();
        if (all == null || all.isEmpty()) {
            throw new IllegalStateException(
                    "Nd4j.getExecutioner().getCustomOperations() returned empty: libnd4j may not have initialized or "
                            + "OpRegistrator is broken. This test cannot proceed.");
        }
        return all;
    }

    private static CustomOpDescriptor descriptorOf(String op) {
        CustomOpDescriptor descriptor = registry().get(op);
        assertNotNull(descriptor, "op '" + op + "' is not registered with libnd4j's OpRegistrator");
        return descriptor;
    }

    private static boolean isUnaryElementwise(String op) {
        return (OpTraits.of(op) & UNARY_ELEMENTWISE) != 0;
    }

    /** The excuse for an op or for an alias of it (an alias shares the op's descriptor and so its hash), or null. */
    private static ArityExcuse excuseFor(String op) {
        ArityExcuse direct = ARITY_EXCEPTIONS.get(op);
        if (direct != null) {
            return direct;
        }
        long hash = descriptorOf(op).getHash();
        for (Map.Entry<String, ArityExcuse> entry : ARITY_EXCEPTIONS.entrySet()) {
            CustomOpDescriptor canonical = registry().get(entry.getKey());
            if (canonical != null && canonical.getHash() == hash) {
                return entry.getValue();
            }
        }
        return null;
    }

    /** Every registered op that carries the trait, in name order so a report is deterministic. */
    private static List<String> unaryElementwiseOps() {
        List<String> ops = new ArrayList<>();
        for (String op : new TreeSet<>(registry().keySet())) {
            if (isUnaryElementwise(op)) {
                ops.add(op);
            }
        }
        if (ops.isEmpty()) {
            throw new IllegalStateException("No registered op carries OP_TRAIT_UNARY_ELEMENTWISE: the trait query or "
                    + "the registry is broken, and every case of this test would pass vacuously.");
        }
        return ops;
    }

    /** Every row of {@code cases} once per backend the run loaded, the backend leading the row. */
    private static Stream<Arguments> onEachBackend(List<Arguments> cases) {
        return configs().flatMap(backend -> cases.stream().map(row -> {
            Object[] values = row.get();
            Object[] withBackend = new Object[values.length + 1];
            withBackend[0] = backend.get()[0];
            System.arraycopy(values, 0, withBackend, 1, values.length);
            return Arguments.of(withBackend);
        }));
    }

    static Stream<Arguments> unaryElementwiseOpArguments() {
        List<Arguments> cases = new ArrayList<>();
        for (String op : unaryElementwiseOps()) {
            cases.add(Arguments.of(op));
        }
        return onEachBackend(cases);
    }

    // ── Shape probe ──────────────────────────────────────────────────────────────

    /** {@code op} over {@code input} with the given integer and floating point arguments, not yet run. */
    private static DynamicCustomOp customOp(String op, INDArray input, long[] iArgs, Double[] tArgs) {
        DynamicCustomOp.DynamicCustomOpsBuilder builder = DynamicCustomOp.builder(op).addInputs(input);
        if (iArgs.length > 0) {
            builder.addIntegerArguments(iArgs);
        }
        if (tArgs.length > 0) {
            builder.addFloatingPointArguments(tArgs);
        }
        return builder.build();
    }

    /** The output shape the native shape function gives {@code op} for one input, or throws what it throws. */
    private static long[] calculateShape(String op, DataType type, long[] shape, long[] iArgs, Double[] tArgs) {
        List<DataBuffer> shapes = customOp(op, Nd4j.create(type, shape), iArgs, tArgs).calculateOutputShape();
        assertNotNull(shapes, "op '" + op + "': the shape function returned no shape list");
        assertEquals(1, shapes.size(), "op '" + op + "': one input must give one output shape");
        return Shape.shape(shapes.get(0).asLong());
    }

    /**
     * The arguments a probe of {@code op} passes: the table's for the op or for an alias of it (an alias shares the
     * descriptor and so its hash), else as many zeros as the descriptor requires.
     */
    private static ProbeArgs probeArgsFor(String op) {
        ProbeArgs tabled = PROBE_ARGS.get(op.toLowerCase(Locale.ROOT));
        if (tabled != null) {
            return tabled;
        }
        CustomOpDescriptor descriptor = descriptorOf(op);
        for (Map.Entry<String, ProbeArgs> entry : PROBE_ARGS.entrySet()) {
            CustomOpDescriptor canonical = registry().get(entry.getKey());
            if (canonical != null && canonical.getHash() == descriptor.getHash()) {
                return entry.getValue();
            }
        }
        Double[] tArgs = new Double[Math.max(descriptor.getNumTArgs(), 0)];
        Arrays.fill(tArgs, 0.0);
        return new ProbeArgs(new long[Math.max(descriptor.getNumIArgs(), 0)], tArgs);
    }

    /**
     * The output shape of {@code op} for an input of {@code shape} in the first probe dtype it accepts. An op none of
     * the dtypes is accepted for fails the test by name with the last native error: nothing is skipped.
     */
    private static long[] probeOutputShape(String op, long[] shape) {
        ProbeArgs args = probeArgsFor(op);
        RuntimeException last = null;
        for (DataType type : PROBE_TYPES) {
            try {
                return calculateShape(op, type, shape, args.iArgs, args.tArgs);
            } catch (RuntimeException e) {
                // an assertion failure is an Error and propagates: only a refused dtype or argument is retried
                last = e;
            }
        }
        throw new AssertionError("op '" + op + "' carries UNARY_ELEMENTWISE but its shape function refused every probe "
                + "dtype " + Arrays.toString(PROBE_TYPES) + " for an input of shape " + Arrays.toString(shape)
                + ". If it needs arguments to answer, add them to PROBE_ARGS. Last native error: "
                + (last == null ? "none" : last.getMessage()), last);
    }

    // ── R1 / R2: the declared arity ──────────────────────────────────────────────

    @ParameterizedTest(name = "backend={0} op={1}")
    @MethodSource("unaryElementwiseOpArguments")
    @DisplayName("R1/R2: a UNARY_ELEMENTWISE op declares one required input and one output, or is a documented exception")
    public void testDeclaresOneRequiredInputAndOneOutput(Nd4jBackend backend, String op) {
        CustomOpDescriptor descriptor = descriptorOf(op);
        ArityExcuse excuse = excuseFor(op);
        int expectedInputs = excuse == null ? 1 : excuse.declaredInputs;
        int expectedOutputs = excuse == null ? 1 : excuse.declaredOutputs;
        String how = excuse == null
                ? "has no documented exception: fix the op's traits (an op that takes more than one required input or "
                + "publishes more than one output must not declare UNARY_ELEMENTWISE) or add it to ARITY_EXCEPTIONS "
                + "with the reason it is still a same-position map of one input"
                : "is a documented exception (" + excuse.reason + ") whose pinned arity no longer matches its descriptor";
        assertEquals(expectedInputs, descriptor.getNumInputs(),
                "op '" + op + "' declares " + descriptor.getNumInputs() + " required inputs and " + how);
        assertEquals(expectedOutputs, descriptor.getNumOutputs(),
                "op '" + op + "' declares " + descriptor.getNumOutputs() + " outputs and " + how);
    }

    @ParameterizedTest(name = "backend={0} exception={1}")
    @MethodSource("arityExceptionArguments")
    @DisplayName("R2: every documented arity exception is still registered, still UNARY_ELEMENTWISE and still reasoned")
    public void testArityExceptionIsStillRegistered(Nd4jBackend backend, String op) {
        assertTrue(OpTraits.isRegistered(op), "ARITY_EXCEPTIONS names '" + op + "', which is not a registered op");
        assertTrue(isUnaryElementwise(op),
                "ARITY_EXCEPTIONS names '" + op + "', which no longer declares UNARY_ELEMENTWISE: remove the entry");
        assertFalse(ARITY_EXCEPTIONS.get(op).reason.trim().isEmpty(), "the exception for '" + op + "' needs a reason");
    }

    static Stream<Arguments> arityExceptionArguments() {
        List<Arguments> cases = new ArrayList<>();
        for (String op : ARITY_EXCEPTIONS.keySet()) {
            cases.add(Arguments.of(op));
        }
        return onEachBackend(cases);
    }

    // ── R3: the shape function maps input 0's shape to the output ────────────────

    @ParameterizedTest(name = "backend={0} op={1}")
    @MethodSource("unaryElementwiseOpArguments")
    @DisplayName("R3: the shape function of a UNARY_ELEMENTWISE op returns input 0's shape")
    public void testOutputShapeIsInputShape(Nd4jBackend backend, String op) {
        for (long[] shape : PROBE_SHAPES) {
            assertArrayEquals(shape, probeOutputShape(op, shape),
                    "op '" + op + "' carries UNARY_ELEMENTWISE but its output shape is not its input's shape "
                            + Arrays.toString(shape) + ": it is not a same-position map, so fusing it into an elementwise "
                            + "run or aliasing its output onto its input is wrong. Fix the op's traits at the op.");
        }
    }

    // ── R4: output element i is a function of input 0's element i alone ──────────

    /** Element {@code i} of a probe input: a bit, a small positive integer, or a quarter step above one. */
    private static double probeValue(DataType type, int i) {
        if (type == DataType.BOOL) {
            return i % 2;
        }
        return type.isIntType() ? i + 1 : 1.25 + 0.25 * i;
    }

    /**
     * The probe input of {@code length} elements of {@code type}: the unmoved one when {@code moved} is negative, else
     * with element {@code moved} replaced by a value well apart from its own (the bit flipped, 16 more, 2.0 more).
     * Every value is exact in every probe dtype and inside the domain of every op of the sweep: positive, and well
     * within the half-precision range.
     */
    private static double[] probeValues(DataType type, int length, int moved) {
        double[] values = new double[length];
        for (int i = 0; i < length; i++) {
            values[i] = probeValue(type, i);
        }
        if (moved >= 0) {
            values[moved] = type == DataType.BOOL ? 1 - values[moved] : values[moved] + (type.isIntType() ? 16 : 2.0);
        }
        return values;
    }

    /** The flat index of the element in the middle of every axis: a neighbour lies on each side along the last axis. */
    private static int centreElement(long[] shape) {
        long flat = 0;
        for (long extent : shape) {
            flat = flat * extent + extent / 2;
        }
        return (int) flat;
    }

    /** The output of {@code op} for an input of {@code type} holding {@code values}, flat in c order. */
    private static double[] runProbe(String op, DataType type, long[] shape, double[] values, ProbeArgs args) {
        INDArray input = Nd4j.createFromArray(values).reshape('c', shape).castTo(type);
        INDArray[] outputs = Nd4j.exec(customOp(op, input, args.iArgs, args.tArgs));
        assertNotNull(outputs, "op '" + op + "': running it returned no outputs");
        assertEquals(1, outputs.length, "op '" + op + "': one input must give one output");
        return outputs[0].castTo(DataType.DOUBLE).dup('c').data().asDouble();
    }

    /**
     * The flat indices of the output elements of {@code op} that differ, bit for bit, between a run on the probe input
     * and a run on a copy of it with element {@code moved} changed, in the first probe dtype the op runs in. An op
     * none of the dtypes runs in fails the test by name with the last native error: nothing is skipped.
     */
    private static List<Integer> changedOutputElements(String op, long[] shape, int moved) {
        ProbeArgs args = probeArgsFor(op);
        int length = 1;
        for (long extent : shape) {
            length *= (int) extent;
        }
        RuntimeException last = null;
        for (DataType type : PROBE_TYPES) {
            double[] before;
            double[] after;
            try {
                before = runProbe(op, type, shape, probeValues(type, length, -1), args);
                after = runProbe(op, type, shape, probeValues(type, length, moved), args);
            } catch (RuntimeException e) {
                // an assertion failure is an Error and propagates: only a refused dtype or argument is retried
                last = e;
                continue;
            }
            assertEquals(before.length, after.length,
                    "op '" + op + "': the length of its output depends on the value of an input element");
            List<Integer> changed = new ArrayList<>();
            for (int i = 0; i < before.length; i++) {
                if (Double.doubleToRawLongBits(before[i]) != Double.doubleToRawLongBits(after[i])) {
                    changed.add(i);
                }
            }
            return changed;
        }
        throw new AssertionError("op '" + op + "' carries UNARY_ELEMENTWISE but no probe dtype "
                + Arrays.toString(PROBE_TYPES) + " ran it on an input of shape " + Arrays.toString(shape)
                + ". If it needs arguments to run, add them to PROBE_ARGS. Last error: "
                + (last == null ? "none" : last.toString()), last);
    }

    @ParameterizedTest(name = "backend={0} op={1}")
    @MethodSource("unaryElementwiseOpArguments")
    @DisplayName("R4: moving one input element moves only the same output element, unless the op declares OFFSET_READ")
    public void testOutputElementDependsOnlyOnSameInputElement(Nd4jBackend backend, String op) {
        boolean declaresOffsetRead = (OpTraits.of(op) & OFFSET_READ) != 0;
        for (long[] shape : PROBE_SHAPES) {
            int moved = centreElement(shape);
            List<Integer> neighbours = changedOutputElements(op, shape, moved);
            neighbours.remove(Integer.valueOf(moved));
            if (!declaresOffsetRead) {
                assertTrue(neighbours.isEmpty(),
                        "op '" + op + "' carries UNARY_ELEMENTWISE but moving input element " + moved + " of a "
                                + Arrays.toString(shape) + " input also moved output elements " + neighbours
                                + ": its output at one position reads another position, so fusing it into a "
                                + "same-position run or aliasing its output onto its input is wrong. Declare "
                                + "OP_TRAIT_OFFSET_READ if the neighbour read is intended, else fix the op's traits "
                                + "at the op.");
            }
        }
    }

    @Test
    @DisplayName("R4 controls: the probe sees pre_emphasis read its neighbour, and a_weighting and relu read only their own element")
    public void testProbeSeesNeighbourReadsAndSamePositionMaps() {
        long[] shape = PROBE_SHAPES[0];
        int moved = centreElement(shape);
        assertEquals(Arrays.asList(moved, moved + 1), changedOutputElements("pre_emphasis", shape, moved),
                "pre_emphasis computes input[i] - c * input[i - 1] along the last axis: moving input element " + moved
                        + " must move its own output element and the next one, or the probe cannot see a neighbour read");
        for (String samePosition : new String[]{"a_weighting", "relu"}) {
            assertEquals(Collections.singletonList(moved), changedOutputElements(samePosition, shape, moved),
                    samePosition + " is a same-position map: moving input element " + moved + " must move exactly "
                            + "output element " + moved + ", or the probe cannot tell a same-position map from a "
                            + "constant one");
        }
    }

    // ── Guards against a vacuous sweep ───────────────────────────────────────────

    @Test
    @DisplayName("the sweep covers the activation, cast, identity and parameterised members of the family")
    public void testSweepIsNotVacuous() {
        // Declarable ops only: the legacy transform families carry no registered descriptor (getOpTraitMask answers
        // them from the legacy table), so the registry this sweep walks does not list them.
        List<String> ops = unaryElementwiseOps();
        for (String expected : new String[]{
                "relu", "tanh", "sigmoid", "cast", "identity", "square", "clipbyvalue", "a_weighting",
                "pre_emphasis", "fused_elementwise_chain", "toggle_bits", "fake_quant_with_min_max_vars"}) {
            assertTrue(ops.contains(expected),
                    "'" + expected + "' must be in the UNARY_ELEMENTWISE sweep (swept: " + ops.size() + " ops)");
        }
    }

    // ── Ops that broke the contract and no longer claim it ───────────────────────

    /**
     * Ops that declared UNARY_ELEMENTWISE without being same-position maps of one input, with the arity or shape
     * fact that breaks the contract. Each states it with the descriptor, so the reason is checked, not asserted.
     */
    static Stream<Arguments> contractBreakers() {
        return onEachBackend(Arrays.asList(
                Arguments.of("kv_cache_dequantize", 2, 1,
                        "two required inputs (the codes and one scale per row); an INT4 code holds two elements"),
                Arguments.of("fp8_dequantize", 2, 1,
                        "two required inputs (the codes and the per-token scales)"),
                Arguments.of("fp8_quantize", 1, 2,
                        "two outputs (the codes and the per-row scales)"),
                Arguments.of("crelu", 1, 1,
                        "doubles the last extent (probed in testShapeChangingOpsDoNotMapInputShapeToOutput)"),
                Arguments.of("crelu_bp", 2, 1,
                        "two required inputs (x and the gradient of the doubled output)"),
                Arguments.of("relu_layer", 3, 1,
                        "three required inputs (x, w, b): a GEMM with an activation epilogue"),
                Arguments.of("swiglu", 1, 1,
                        "halves the last extent and reads two input elements per output element"),
                Arguments.of("geglu", 1, 1,
                        "halves the last extent and reads two input elements per output element"),
                Arguments.of("reglu", 1, 1,
                        "halves the last extent and reads two input elements per output element"),
                Arguments.of("bitcast", 1, 1,
                        "a width-changing bitcast appends or folds the trailing axis"),
                Arguments.of("identity_bp", 2, 1,
                        "returns input 1 (the gradient), not a map of input 0"),
                Arguments.of("dropout", 1, 2,
                        "two outputs (the dropped values and the mask)"),
                Arguments.of("dropout_bp", 3, 1,
                        "three required inputs (x, the mask and the gradient)"),
                Arguments.of("alpha_dropout", 1, 2,
                        "two outputs (the dropped values and the mask)"),
                Arguments.of("alpha_dropout_bp", 3, 1,
                        "three required inputs (x, the mask and the gradient)"),
                Arguments.of("fake_quant_with_min_max_vars_per_channel", 3, 1,
                        "three required inputs: min and max are per-channel operands read at the last-axis coordinate")));
    }

    @ParameterizedTest(name = "backend={0} op={1}")
    @MethodSource("contractBreakers")
    @DisplayName("an op that is not a same-position map of one input does not declare UNARY_ELEMENTWISE")
    public void testContractBreakerDoesNotClaimTheTrait(Nd4jBackend backend, String op, int inputs, int outputs,
                                                        String reason) {
        assertTrue(OpTraits.isRegistered(op), "op '" + op + "' is not registered");
        CustomOpDescriptor descriptor = descriptorOf(op);
        assertEquals(inputs, descriptor.getNumInputs(),
                "op '" + op + "' (" + reason + ") must declare " + inputs + " required inputs");
        assertEquals(outputs, descriptor.getNumOutputs(),
                "op '" + op + "' (" + reason + ") must declare " + outputs + " outputs");
        long mask = OpTraits.of(op);
        assertEquals(0L, mask & UNARY_ELEMENTWISE,
                "op '" + op + "' (" + reason + ") must not declare UNARY_ELEMENTWISE: FusionPass and NativePlanCompiler "
                        + "would chain it behind a same-position member or alias its output onto its input");
        assertTrue((mask & FULLY_WRITING) != 0, "op '" + op + "' still fully writes its output");
    }

    @Test
    @DisplayName("an op whose output is not input 0's shape says so: crelu doubles, the GLU family halves, bitcast re-reads")
    public void testShapeChangingOpsDoNotMapInputShapeToOutput() {
        assertArrayEquals(new long[]{3, 10},
                calculateShape("crelu", DataType.FLOAT, new long[]{3, 5}, new long[0], new Double[0]),
                "crelu concatenates relu(x) and relu(-x) on the last axis");
        for (String glu : new String[]{"swiglu", "geglu", "reglu"}) {
            assertArrayEquals(new long[]{3, 3},
                    calculateShape(glu, DataType.FLOAT, new long[]{3, 6}, new long[0], new Double[0]),
                    glu + " halves the last extent");
        }
        assertArrayEquals(new long[]{3, 5, 4},
                calculateShape("bitcast", DataType.FLOAT, new long[]{3, 5}, new long[]{DataType.BYTE.toInt()},
                        new Double[0]),
                "a FLOAT to BYTE bitcast appends an axis of the width ratio");
    }

    @Test
    @DisplayName("fake_quant_with_min_max_vars_per_channel is a three-operand elementwise op")
    public void testPerChannelFakeQuantIsTernary() {
        assertTrue(OpTraits.isRegistered("fake_quant_with_min_max_vars_per_channel"));
        assertEquals(TERNARY_ELEMENTWISE, OpTraits.of("fake_quant_with_min_max_vars_per_channel") & TERNARY_ELEMENTWISE,
                "its input, min and max are three operands, so it is TERNARY_ELEMENTWISE, not UNARY_ELEMENTWISE");
    }

    // ── R4: a neighbour read is declared, and vetoes the same-position consumers ─

    @Test
    @DisplayName("R4: pre_emphasis reads its neighbour and says so; a_weighting is a plain same-position map")
    public void testOffsetReadIsDeclared() {
        long preEmphasis = OpTraits.of("pre_emphasis");
        assertTrue((preEmphasis & UNARY_ELEMENTWISE) != 0, "pre_emphasis is still a per-element map");
        assertTrue((preEmphasis & OFFSET_READ) != 0,
                "pre_emphasis computes input[i] - c * input[i - 1]: without OFFSET_READ it would be chained or "
                        + "aliased in place as a same-position member");
        long aWeighting = OpTraits.of("a_weighting");
        assertTrue((aWeighting & UNARY_ELEMENTWISE) != 0, "a_weighting is a per-element map");
        assertEquals(0L, aWeighting & OFFSET_READ, "a_weighting reads only the element it writes");
    }
}
