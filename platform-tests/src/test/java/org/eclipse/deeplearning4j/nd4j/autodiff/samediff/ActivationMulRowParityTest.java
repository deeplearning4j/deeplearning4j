/* SPDX-License-Identifier: Apache-2.0 */
package org.eclipse.deeplearning4j.nd4j.autodiff.samediff;

import org.junit.jupiter.api.parallel.Isolated;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;
import org.junit.jupiter.params.provider.ValueSource;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.diagnostics.DspDiagnostics;
import org.nd4j.autodiff.samediff.internal.InferenceSession;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.api.ops.OpContext;
import org.nd4j.linalg.api.ops.contract.KernelSpecContract;
import org.nd4j.linalg.api.ops.contract.OpSignature;
import org.nd4j.linalg.api.ops.impl.transforms.custom.GeluAndMul;
import org.nd4j.linalg.api.ops.impl.transforms.custom.SiluAndMul;
import org.nd4j.linalg.factory.Nd4j;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.HashSet;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.function.Supplier;
import java.util.regex.Matcher;
import java.util.regex.Pattern;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assumptions.assumeFalse;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * The activation-and-multiply rows {@code gelu_and_mul} and {@code silu_and_mul} held to native: the erf and the tanh
 * form of {@code gelu_and_mul} (iArg 0, {@code useTanhApprox}) and {@code silu_and_mul}, at FLOAT, HALF, BFLOAT16 and
 * DOUBLE, over every gate / up / output storage tuple.
 *
 * <p>Native keeps the gate X, the up operand Y and the output Z in their own, independent floating types: the
 * activation evaluates in AggregateType of X and rounds to X, the product evaluates in the promoted accumulation type
 * of X, Y and Z and rounds once at the store ({@code ActivationMulSignature.h}). One PROMOTED signature with an
 * independent float output states every one of the 4 x 4 x 4 tuples ({@code PromotedValueOutputSignature.h}): the
 * compute type is the accumulation type of all three operands, the body's rounding is the round to X, and where X's own
 * accumulation type is narrower than that compute type (a DOUBLE up operand or output beside a narrower gate) the
 * activation evaluates scoped to it. Nothing is left to the native route. The class checks three things:
 * <ul>
 *   <li>the contract the native catalog reports is one PROMOTED signature over every floating gate, up and output
 *       type, whose output is independent of the gate's;</li>
 *   <li>the backend-free reference lane, which evaluates the row's own central program for the exact call (the tanh
 *       form through its iArg variant, the output in the tuple's third type), equals native bit for bit for every one
 *       of the 64 tuples; takes the tanh form for every iArg 0 whose int is nonzero, bit for bit with native (native
 *       tests {@code int useTanh = INT_ARG(0)} after narrowing, so 2, -1 and INT_MAX are the tanh form beside the
 *       documented 1); and declines a nonzero iArg 0 whose low 32 bits are zero (2^32, LONG_MIN), which native runs
 *       as the erf form only through that narrowing, so native runs that call;</li>
 *   <li>each compiled lane of the artifact that takes the row at both storages, pinned for the call, emits it for every
 *       gate / up pair (SameDiff types the output as the gate's, so the compiled sweep is the 16 tuples whose output is
 *       the gate's type) and equals native: bit for bit, except where the lane's evaluator carries a declared ULP bound
 *       for the erf or the tanh ({@link TranscendentalUlp}, read from the catalog inventory; this class states no
 *       bound). A lane that declares one is given a non-negative gate, where {@code 1 + erf} and {@code 1 + tanh} do
 *       not cancel and the flat bound is the row's bound. The widened iArgs run the same way: every nonzero-int iArg 0
 *       is emitted by a lane that takes the tanh form and equals native, and a narrowed-to-zero iArg 0 is supplied by
 *       native inside the lane's plan.</li>
 * </ul>
 */
@Isolated("Changes the process-wide helper switch, the DSP switches and the diagnostics")
class ActivationMulRowParityTest {

    private static final int ROWS = 4;
    private static final int COLS = 40;
    private static final int REPLAYS = 2;

    private static final DataType[] FLOATS = {DataType.FLOAT, DataType.HALF, DataType.BFLOAT16, DataType.DOUBLE};
    private static final List<LaneUnderTest> LANES = Arrays.asList(LaneUnderTest.CPU_MLIR, LaneUnderTest.MLX,
            LaneUnderTest.OPENVINO, LaneUnderTest.TRITON, LaneUnderTest.VULKAN, LaneUnderTest.NVRTC,
            LaneUnderTest.PTX);

    private static final Pattern ENGINE_FMA_POLICY =
            Pattern.compile("^ENGINE_FMA_POLICY (\\S+) (\\S+)$", Pattern.MULTILINE);

    /** Gate edge values, laid over the head of the sweep: zeros of both signs, the activation's knees, both
     *  overflows of each storage, infinities and NaN. */
    private static final double[] GATE_EDGES = {0.0, -0.0, 1.0, -1.0, 0.5, -0.5, 2.0, -2.0, 3.0, -3.0, 6.0, -6.0,
            20.0, -20.0, 1e-4, -1e-4, 1e-30, -1e-30, 0.7071067811865476, -0.7071067811865476, 2.5, -2.5, 4.0, 0.1,
            -0.1, 8.0, -8.0, 65504.0, -65504.0, 1e6, -1e6, 3e38, -3e38, Double.POSITIVE_INFINITY,
            Double.NEGATIVE_INFINITY, Double.NaN};

    /** Up edge values: unit and fractional scales, both signs of zero, values whose product with a gate overflows
     *  HALF, infinities and NaN. */
    private static final double[] UP_EDGES = {1.0, -1.0, 0.5, 2.0, -3.0, 0.125, 1.25, 3.0, 100.0, -100.0, 65504.0,
            -65504.0, 1e-5, -1e-5, 0.0, -0.0, 1e30, -1e30, Double.POSITIVE_INFINITY, Double.NEGATIVE_INFINITY,
            Double.NaN};

    /** iArg 0 values whose int is nonzero. Native tests {@code int useTanh = INT_ARG(0)} after it narrows the 64-bit
     *  argument to int, so each is the tanh form: the documented 1, the values the family widens to (2, -1, 7, both
     *  int extremes, the first values past each int bound) and 64-bit values whose low 32 bits are nonzero. */
    private static final long[] TANH_FORM_IARGS = {1L, 2L, -1L, 7L, Integer.MIN_VALUE, Integer.MAX_VALUE,
            2147483648L, -2147483649L, 4294967297L, Long.MAX_VALUE};

    /** Nonzero iArg 0 values whose low 32 bits are zero. Native narrows each to the int 0 and runs the erf form, a wrap
     *  the row neither states nor depends on, so these calls are native's to run. */
    private static final long[] NARROWED_TO_ZERO_IARGS = {4294967296L, -4294967296L, 8589934592L, Long.MIN_VALUE};

    /** One program of the two rows. {@code leaf} is the transcendental whose vendor evaluation the central ULP table
     *  bounds for the program, or {@code null} for the program whose bound the catalog reports by row. */
    enum Variant {
        GELU_ERF("gelu_and_mul", "erf"),
        GELU_TANH("gelu_and_mul", "tanh"),
        SILU("silu_and_mul", null);

        final String row;
        final String leaf;

        Variant(String row, String leaf) {
            this.row = row;
            this.leaf = leaf;
        }

        /** The eager op over {@code gate} and {@code up}; the Java op passes iArg 0 explicitly (0 or 1). */
        DynamicCustomOp op(INDArray gate, INDArray up) {
            switch (this) {
                case GELU_ERF:
                    return new GeluAndMul(gate, up, false);
                case GELU_TANH:
                    return new GeluAndMul(gate, up, true);
                default:
                    return new SiluAndMul(gate, up);
            }
        }

        /** The eager op over {@code gate} and {@code up} writing into the caller's {@code output}: native stores into
         *  it in its own type, which is the tuple's third operand (the default output is the gate's type). */
        DynamicCustomOp op(INDArray gate, INDArray up, INDArray output) {
            final DynamicCustomOp op = op(gate, up);
            op.addOutputArgument(output);
            return op;
        }

        /** The same op as one node of a SameDiff graph. */
        SDVariable output(SameDiff sd, SDVariable gate, SDVariable up) {
            switch (this) {
                case GELU_ERF:
                    return new GeluAndMul(sd, gate, up, false).outputVariable();
                case GELU_TANH:
                    return new GeluAndMul(sd, gate, up, true).outputVariable();
                default:
                    return new SiluAndMul(sd, gate, up).outputVariable();
            }
        }
    }

    // ---- deterministic operands ------------------------------------------------------------------------------------

    private static INDArray gateOperand(DataType dtype, boolean nonNegative) {
        final double[] scales = {1.0, 4.0, 12.0};
        final double[] values = new double[ROWS * COLS];
        for (int i = 0; i < values.length; i++) {
            final double t = ((i * 37) % 997) / 997.0;
            values[i] = (t * 2.0 - 1.0) * scales[i % scales.length];
        }
        for (int e = 0; e < GATE_EDGES.length; e++) values[e] = GATE_EDGES[e];
        if (nonNegative) {
            for (int i = 0; i < values.length; i++) values[i] = Math.abs(values[i]);
        }
        return Nd4j.createFromArray(values).reshape(ROWS, COLS).castTo(dtype);
    }

    private static INDArray upOperand(DataType dtype) {
        final double[] scales = {1.0, 8.0, 300.0, 40000.0};
        final double[] values = new double[ROWS * COLS];
        for (int i = 0; i < values.length; i++) {
            final double t = ((i * 53 + 11) % 991) / 991.0;
            values[i] = (t * 2.0 - 1.0) * scales[i % scales.length];
        }
        for (int e = 0; e < GATE_EDGES.length; e++) values[e] = UP_EDGES[(e * 5 + 1) % UP_EDGES.length];
        return Nd4j.createFromArray(values).reshape(ROWS, COLS).castTo(dtype);
    }

    // ---- native and the reference lane -----------------------------------------------------------------------------

    /** Native's own result: the eager op with platform helpers withdrawn, the baseline every lane is held to. */
    private static INDArray nativeOutput(DynamicCustomOp op) {
        final boolean helpers = Nd4j.getEnvironment().helpersAllowed();
        Nd4j.getEnvironment().allowHelpers(false);
        try {
            return Nd4j.exec(op)[0].dup();
        } finally {
            Nd4j.getEnvironment().allowHelpers(helpers);
        }
    }

    /** {@code gelu_and_mul} over {@code gate} and {@code up} with iArg 0 exactly {@code useTanhApprox}: a call that
     *  names any integer, which the Java op class (0 or 1) cannot. */
    private static DynamicCustomOp geluAndMul(INDArray gate, INDArray up, long useTanhApprox) {
        return DynamicCustomOp.builder("gelu_and_mul").addInputs(gate, up).addIntegerArguments(useTanhApprox).build();
    }

    /** The same call as one node of a SameDiff graph. */
    private static SDVariable geluAndMulOutput(SameDiff sd, SDVariable gate, SDVariable up, long useTanhApprox) {
        final GeluAndMul op = new GeluAndMul(sd, gate, up, false);
        op.clearIArguments();
        op.addIArgument(useTanhApprox);
        return op.outputVariable();
    }

    /** True when two outputs hold the same bits everywhere (every NaN equal), as the parity comparison reads them. */
    private static boolean sameBits(INDArray a, INDArray b) {
        if (a.dataType() == DataType.DOUBLE) {
            return Arrays.equals(a.dup('c').data().asDouble(), b.dup('c').data().asDouble());
        }
        return Arrays.equals(a.castTo(DataType.FLOAT).dup('c').data().asFloat(),
                b.castTo(DataType.FLOAT).dup('c').data().asFloat());
    }

    /** The reference lane's verdict for {@code op} ({@code ""} when it evaluated) and its output when it did. */
    private static final class ReferenceResult {
        final String verdict;
        final INDArray output;

        ReferenceResult(String verdict, INDArray output) {
            this.verdict = verdict;
            this.output = output;
        }

        /** The reference lane has no program for the call: native runs it. */
        boolean declines() {
            return verdict.startsWith("NO_PROGRAM") || verdict.startsWith("REFERENCE_DECLINES:")
                    || verdict.startsWith("REJECTED:");
        }
    }

    private static ReferenceResult referenceLane(DynamicCustomOp op, String context) {
        final OpContext opContext = KernelCatalogConstruction.eagerContextWithOutputs(op);
        try {
            final String verdict =
                    Nd4j.getNativeOps().evaluateOpOnReferenceLane(null, op.opHash(), opContext.contextPointer());
            return new ReferenceResult(verdict, verdict.isEmpty() ? opContext.getOutputArrays().get(0).dup() : null);
        } finally {
            try {
                opContext.close();
            } catch (Exception e) {
                throw new RuntimeException(context + ": failed to close the reference-lane OpContext", e);
            }
        }
    }

    // ---- 1. the contract the catalog reports -----------------------------------------------------------------------

    /** True when a signature covers the gate and up types and its output mask holds {@code out}. */
    private static boolean admits(KernelSpecContract contract, DataType gate, DataType up, DataType out) {
        for (OpSignature signature : contract.getSignatures()) {
            if (signature.accepts(gate, up) && signature.getOutput().contains(out)) return true;
        }
        return false;
    }

    @ParameterizedTest(name = "{0}")
    @ValueSource(strings = {"gelu_and_mul", "silu_and_mul"})
    void theRowStatesEveryTupleNativeAdmits(String row) {
        final KernelSpecContract contract = KernelSpecContract.contract(row);
        assertNotNull(contract, row + " has no KernelSpec row");
        for (DataType gate : FLOATS) {
            for (DataType up : FLOATS) {
                for (DataType out : FLOATS) {
                    assertTrue(admits(contract, gate, up, out),
                            row + "(" + gate + ", " + up + ") -> " + out + ": admitted by a signature");
                }
                // A call whose operands share one type stores that type (a mixed call's default output is the
                // ADR-0166 join, one of the types the signature admits).
                if (gate == up) {
                    assertEquals(gate, KernelSpecContract.outputType(row, gate, up),
                            row + "(" + gate + ", " + up + "): a uniform call stores its own type");
                }
            }
        }
    }

    @ParameterizedTest(name = "{0}")
    @ValueSource(strings = {"gelu_and_mul", "silu_and_mul"})
    void theRowStatesOnePromotedSignatureWithAnIndependentFloatOutput(String row) {
        final KernelSpecContract contract = KernelSpecContract.contract(row);
        assertNotNull(contract, row + " has no KernelSpec row");
        final Set<DataType> floating = new HashSet<>(Arrays.asList(FLOATS));
        final Set<DataType> allFloats = new HashSet<>(floating);
        allFloats.add(DataType.FLOAT8);
        allFloats.add(DataType.FLOAT8_E5M2);
        assertTrue(contract.getDtypes().containsAll(floating) && allFloats.containsAll(contract.getDtypes()),
                row + ": the effective dtype mask is native's ALL_FLOATS, got " + contract.getDtypes());
        assertFalse(contract.getSignatures().isEmpty(), row + ": signature present");
        final OpSignature signature = contract.getSignatures().get(0);
        assertEquals("PROMOTED", signature.getCompute(), row + ": compute type");
        assertEquals("ANY_IN_MASK", signature.getOutputRule(), row + ": the output is not input 0's type");
        assertTrue(signature.isIndependentOutputType(), row + ": the output type is the caller's");
        assertFalse(signature.isSameInputTypes(), row + ": the operands keep their own storage types");
        assertTrue(signature.isBodyDescribes(), row + ": the body is the signature's equation");
        assertTrue(signature.getPredicateInputs().isEmpty() && signature.getIndexInputs().isEmpty(),
                row + ": every operand is a value");
        assertEquals(2, signature.getInputs().size(), row + ": gate and up");
        assertEquals(floating, signature.getInputs().get(0), row + ": every gate storage is described");
        assertEquals(floating, signature.getInputs().get(1), row + ": every up storage is described");
        assertEquals(floating, signature.getOutput(), row + ": every output storage is described");
    }

    // ---- 2. the reference lane against native ----------------------------------------------------------------------

    static Stream<Arguments> everyTuple() {
        final List<Arguments> cells = new ArrayList<>();
        for (Variant variant : Variant.values()) {
            for (DataType gate : FLOATS) {
                for (DataType up : FLOATS) {
                    for (DataType out : FLOATS) cells.add(Arguments.of(variant, gate, up, out));
                }
            }
        }
        return cells.stream();
    }

    /** Every (gate, up, output) tuple native admits: the reference lane runs the row's program for it and equals
     *  native bit for bit, the product's one rounding being the store into the output's type. */
    @ParameterizedTest(name = "{0}({1}, {2}) -> {3}")
    @MethodSource("everyTuple")
    void referenceLaneEqualsNativeOnEveryTuple(Variant variant, DataType gateType, DataType upType,
                                               DataType outType) {
        final String context = variant + "(" + gateType + ", " + upType + ") -> " + outType;
        final INDArray gate = gateOperand(gateType, false);
        final INDArray up = upOperand(upType);
        final INDArray expected = nativeOutput(variant.op(gate, up, Nd4j.create(outType, ROWS, COLS)));
        assertEquals(outType, expected.dataType(), context + ": native stores into the caller's output type");

        final ReferenceResult reference =
                referenceLane(variant.op(gate, up, Nd4j.create(outType, ROWS, COLS)), context);
        assertEquals("", reference.verdict, context + ": the row states this tuple, so the reference lane runs it");
        assertEquals(outType, reference.output.dataType(), context + ": the reference lane stores the output's type");
        KernelCatalogComparison.assertBitExact(context, expected, reference.output);
    }

    @ParameterizedTest(name = "{0}")
    @ValueSource(strings = {"FLOAT", "HALF", "BFLOAT16", "DOUBLE"})
    void anOmittedIArgIsTheErfFormOfNative(String dtypeName) {
        final DataType dtype = DataType.valueOf(dtypeName);
        final INDArray gate = gateOperand(dtype, false);
        final INDArray up = upOperand(dtype);
        final String context = "gelu_and_mul without iArgs " + dtype;
        final INDArray expected =
                nativeOutput(DynamicCustomOp.builder("gelu_and_mul").addInputs(gate, up).build());
        final ReferenceResult reference =
                referenceLane(DynamicCustomOp.builder("gelu_and_mul").addInputs(gate, up).build(), context);
        assertEquals("", reference.verdict, context + ": an omitted iArg reads 0, the erf form the row states");
        KernelCatalogComparison.assertBitExact(context, expected, reference.output);
    }

    static Stream<Arguments> everyTanhFormIArgAtEveryFloat() {
        final List<Arguments> cells = new ArrayList<>();
        for (DataType dtype : FLOATS) {
            for (long useTanhApprox : TANH_FORM_IARGS) cells.add(Arguments.of(dtype, useTanhApprox));
        }
        return cells.stream();
    }

    /** Native tests iArg 0 after it narrows to int, so every value whose int is nonzero is the tanh form, not only the
     *  documented 1: the reference lane runs the row's tanh program for each and equals native bit for bit. */
    @ParameterizedTest(name = "{0} iArg {1}")
    @MethodSource("everyTanhFormIArgAtEveryFloat")
    void everyIArgWhoseIntIsNonzeroIsTheTanhFormOfNative(DataType dtype, long useTanhApprox) {
        final INDArray gate = gateOperand(dtype, false);
        final INDArray up = upOperand(dtype);
        final String context = "gelu_and_mul iArg " + useTanhApprox + " " + dtype;
        final INDArray expected = nativeOutput(geluAndMul(gate, up, useTanhApprox));
        final ReferenceResult reference = referenceLane(geluAndMul(gate, up, useTanhApprox), context);
        assertEquals("", reference.verdict, context + ": the iArg's int is nonzero, the tanh form the row states");
        KernelCatalogComparison.assertBitExact(context, expected, reference.output);
        // Where one rounding of the gate cannot hide the gap between the forms, the sweep tells them apart: a program
        // that stated the erf form for this call would not be native's output.
        if (dtype == DataType.FLOAT || dtype == DataType.DOUBLE) {
            assertFalse(sameBits(expected, nativeOutput(Variant.GELU_ERF.op(gate, up))),
                    context + ": the sweep must tell the tanh form from the erf form");
        }
    }

    static Stream<Arguments> everyIArgNativeNarrowsToZero() {
        final List<Arguments> cells = new ArrayList<>();
        for (long useTanhApprox : NARROWED_TO_ZERO_IARGS) cells.add(Arguments.of(useTanhApprox));
        return cells.stream();
    }

    /** A nonzero iArg 0 whose low 32 bits are zero is the erf form to native only because native narrows it to the int
     *  0. The row neither states nor depends on that wrap: its pin of iArg 0 to 0 fails, the reference lane has no
     *  program for the call, and native runs it. */
    @ParameterizedTest(name = "{0}")
    @MethodSource("everyIArgNativeNarrowsToZero")
    void aNonzeroIArgThatNativeNarrowsToZeroIsNativesToRun(long useTanhApprox) {
        final INDArray gate = gateOperand(DataType.FLOAT, false);
        final INDArray up = upOperand(DataType.FLOAT);
        final String context = "gelu_and_mul iArg " + useTanhApprox;
        final ReferenceResult reference = referenceLane(geluAndMul(gate, up, useTanhApprox), context);
        assertTrue(reference.declines(), context + ": the row states the erf form for iArg 0 = 0 and the tanh form for "
                + "a nonzero int, and this is neither, got " + reference.verdict);
        if (!Nd4j.getBackend().getClass().getSimpleName().contains("Vulkan")) {
            final INDArray ran = nativeOutput(geluAndMul(gate, up, useTanhApprox));
            assertArrayEquals(gate.shape(), ran.shape(), context + ": native runs the call the row declined");
        }
    }

    // ---- 3. the compiled lanes against native ----------------------------------------------------------------------

    /** Every gate / up pair, output in the gate's type (SameDiff types the op's output as input 0's, so a graph cannot
     *  name another output type; the reference lane test above is the one that sweeps it). */
    static Stream<Arguments> everyPairOnEveryLane() {
        final List<Arguments> cells = new ArrayList<>();
        for (LaneUnderTest lane : LANES) {
            for (Variant variant : Variant.values()) {
                for (DataType gate : FLOATS) {
                    for (DataType up : FLOATS) cells.add(Arguments.of(lane, variant, gate, up));
                }
            }
        }
        return cells.stream();
    }

    @ParameterizedTest(name = "{0}/{1}({2}, {3})")
    @MethodSource("everyPairOnEveryLane")
    void laneEqualsNativeOnEveryPair(LaneUnderTest lane, Variant variant, DataType gateType, DataType upType) {
        lane.requireRunnable();
        final String context = lane + "/" + variant + "(" + gateType + ", " + upType + ")";
        assumeLaneTakes(lane, variant.row, gateType);
        assumeLaneTakes(lane, variant.row, upType);
        if (variant == Variant.GELU_TANH) {
            // The tanh form is the row's iArg variant, which the coverage census does not sweep: the census cell of
            // the tanh row says whether the lane maps the primitive, and the form's sum of a gate and a product
            // contracts as the target decides on a lane whose own code generator decides contraction.
            assumeLaneTakes(lane, "tanh", gateType);
            assumeFalse(vendorDecidesContraction(lane),
                    lane + " lets its target decide whether a product-fed sum contracts, which the tanh form's "
                            + "gate + c * gate^3 is");
        }

        final boolean unitGain = evaluatesLeafWithItsOwnLibrary(lane, variant, gateType);
        final INDArray gate = gateOperand(gateType, unitGain);
        final INDArray up = upOperand(upType);
        final INDArray expected = nativeOutput(variant.op(gate, up));
        assertLaneEmitsLikeNative(lane, variant, context, gateType, upType, gate, up, expected, variant::output);
    }

    /** The widened iArgs the compiled lanes run: values whose int is nonzero beyond the documented 1, at every sign and
     *  width class the family selects (a small positive, a negative, the int minimum, a 64-bit value whose low 32 bits
     *  are 1). Every one resolves to the one interned tanh variant, so a lane's program is the same for all of them. */
    static Stream<Arguments> widenedIArgOnEveryLane() {
        final long[] widened = {2L, -1L, Integer.MIN_VALUE, 4294967297L};
        final List<Arguments> cells = new ArrayList<>();
        for (LaneUnderTest lane : LANES) {
            for (long useTanhApprox : widened) cells.add(Arguments.of(lane, useTanhApprox));
        }
        return cells.stream();
    }

    /** An iArg 0 whose int is nonzero but is not the documented 1 is the tanh form on a compiled lane too: a lane that
     *  takes the tanh form emits it for the call, and its output equals native's under the same bound the documented 1
     *  is held to. */
    @ParameterizedTest(name = "{0}/iArg {1}")
    @MethodSource("widenedIArgOnEveryLane")
    void laneEqualsNativeOnEveryWidenedIArg(LaneUnderTest lane, long useTanhApprox) {
        lane.requireRunnable();
        final DataType dtype = DataType.FLOAT;
        final String context = lane + "/gelu_and_mul iArg " + useTanhApprox + " (" + dtype + ")";
        assumeLaneTakes(lane, Variant.GELU_TANH.row, dtype);
        assumeLaneTakes(lane, "tanh", dtype);
        assumeFalse(vendorDecidesContraction(lane),
                lane + " lets its target decide whether a product-fed sum contracts, which the tanh form's "
                        + "gate + c * gate^3 is");

        final boolean unitGain = evaluatesLeafWithItsOwnLibrary(lane, Variant.GELU_TANH, dtype);
        final INDArray gate = gateOperand(dtype, unitGain);
        final INDArray up = upOperand(dtype);
        final INDArray expected = nativeOutput(geluAndMul(gate, up, useTanhApprox));
        assertLaneEmitsLikeNative(lane, Variant.GELU_TANH, context, dtype, dtype, gate, up, expected,
                (sd, gateVariable, upVariable) -> geluAndMulOutput(sd, gateVariable, upVariable, useTanhApprox));
    }

    /** A narrowed-to-zero iArg 0 in a graph: no program states the call, so the plan runs native's own op and the
     *  output is native's, bit for bit. */
    @ParameterizedTest(name = "{0}")
    @MethodSource("everyIArgNativeNarrowsToZero")
    void aNarrowedToZeroIArgInAGraphRunsNative(long useTanhApprox) {
        assumeFalse(Nd4j.getBackend().getClass().getSimpleName().contains("Vulkan"),
                "Vulkan is device-only and has no non-KernelSpec native fallback for intentionally declined calls");
        final INDArray gate = gateOperand(DataType.FLOAT, false);
        final INDArray up = upOperand(DataType.FLOAT);
        final String context = "graph gelu_and_mul iArg " + useTanhApprox;
        final INDArray expected = nativeOutput(geluAndMul(gate, up, useTanhApprox));
        try (SameDiff sd = SameDiff.create()) {
            final SDVariable gateVariable = sd.placeHolder("gate", DataType.FLOAT, ROWS, COLS);
            final SDVariable upVariable = sd.placeHolder("up", DataType.FLOAT, ROWS, COLS);
            geluAndMulOutput(sd, gateVariable, upVariable, useTanhApprox).rename("out");
            sd.setOutputs("out");
            final Map<String, INDArray> feed = new LinkedHashMap<>();
            feed.put("gate", gate);
            feed.put("up", up);
            KernelCatalogComparison.assertBitExact(context, expected, sd.output(feed, "out").get("out").dup());
        }
    }

    // ---- 4. every (gate X, up Y, output Z) tuple on the compiled lanes ---------------------------------------------

    /**
     * The row as one graph node whose output variable is declared at {@code outputType}: the Java op classes type
     * their output as input 0's ({@code calculateOutputDataTypes}), so a graph built from them can only name Z == X.
     * The graph op here wraps the same row and the same iArg 0 in a {@code DynamicCustomOp} that states the output
     * type itself, as the block-decode and crelu lane tests do.
     */
    private static SDVariable pinnedOutput(Variant variant, SameDiff sd, SDVariable gate, SDVariable up,
                                           DataType outputType) {
        final DynamicCustomOp op = new DynamicCustomOp(variant.row, sd, new SDVariable[] {gate, up}, false) {
            @Override
            public List<DataType> calculateOutputDataTypes(List<DataType> inputTypes) {
                return Collections.singletonList(outputType);
            }

            @Override
            public int getNumOutputs() {
                return 1;
            }
        };
        // silu_and_mul takes no integer argument; gelu_and_mul's iArg 0 is useTanhApprox (0 erf, 1 tanh).
        if (variant != Variant.SILU) op.addIArgument(variant == Variant.GELU_TANH ? 1L : 0L);
        op.addDArgument(outputType);
        return op.outputVariable();
    }

    static Stream<Arguments> everyTupleOnEveryLane() {
        final List<Arguments> cells = new ArrayList<>();
        for (LaneUnderTest lane : LANES) {
            for (Variant variant : Variant.values()) {
                for (DataType gate : FLOATS) {
                    for (DataType up : FLOATS) {
                        for (DataType out : FLOATS) cells.add(Arguments.of(lane, variant, gate, up, out));
                    }
                }
            }
        }
        return cells.stream();
    }

    /**
     * The 64 (gate X, up Y, output Z) tuples native admits, on every compiled lane. Native stores into the caller's
     * output in its own type (the 3-argument {@link Variant#op}), so Z is the type the output array has, and the
     * graph declares the same Z. A lane that does not take the row at one of the three types declines it with the
     * census cause the skip message carries (the lane then runs native, which carries no lane assertion). The output
     * the lane returns must be Z, so a graph that silently re-typed its output to X could not satisfy the cell.
     */
    @ParameterizedTest(name = "{0}/{1}({2}, {3}) -> {4}")
    @MethodSource("everyTupleOnEveryLane")
    void laneEqualsNativeOnEveryTuple(LaneUnderTest lane, Variant variant, DataType gateType, DataType upType,
                                      DataType outputType) {
        lane.requireRunnable();
        final String context = lane + "/" + variant + "(" + gateType + ", " + upType + ") -> " + outputType;
        assumeLaneTakes(lane, variant.row, gateType);
        assumeLaneTakes(lane, variant.row, upType);
        assumeLaneTakes(lane, variant.row, outputType);
        if (variant == Variant.GELU_TANH) {
            assumeLaneTakes(lane, "tanh", gateType);
            assumeFalse(vendorDecidesContraction(lane),
                    lane + " lets its target decide whether a product-fed sum contracts, which the tanh form's "
                            + "gate + c * gate^3 is");
        }
        final boolean unitGain = evaluatesLeafWithItsOwnLibrary(lane, variant, gateType);
        final INDArray gate = gateOperand(gateType, unitGain);
        final INDArray up = upOperand(upType);
        final INDArray expected = nativeOutput(variant.op(gate, up, Nd4j.create(outputType, ROWS, COLS)));
        assertEquals(outputType, expected.dataType(), context + ": native stored into an output of another type");
        assertLaneEmitsLikeNative(lane, variant, context, gateType, upType, gate, up, expected,
                (sd, gateVariable, upVariable) -> pinnedOutput(variant, sd, gateVariable, upVariable, outputType));
    }

    /** One node of a graph over the gate and up placeholders. */
    private interface GraphNode {
        SDVariable output(SameDiff sd, SDVariable gate, SDVariable up);
    }

    /**
     * Runs {@code node} as the one op of a graph pinned to {@code lane} over {@code gate} and {@code up}, holds the
     * lane's first run and every replay to {@code expected} ({@link #assertMatchesNative} for {@code comparison}), and
     * shows the lane emitted the op between them.
     */
    private static void assertLaneEmitsLikeNative(LaneUnderTest lane, Variant comparison, String context,
                                                  DataType gateType, DataType upType, INDArray gate, INDArray up,
                                                  INDArray expected, GraphNode node) {
        final boolean dsp = InferenceSession.isDynamicShapePlanEnabled();
        final Runnable restore = lane.applyEnvironment();
        try (SameDiff sd = SameDiff.create(); DspDiagnostics.Scope scope = DspDiagnostics.scope(DspDiagnostics.ALL)) {
            InferenceSession.setDynamicShapePlanEnabled(true);
            final SDVariable gateVariable = sd.placeHolder("gate", gateType, ROWS, COLS);
            final SDVariable upVariable = sd.placeHolder("up", upType, ROWS, COLS);
            node.output(sd, gateVariable, upVariable).rename("out");
            sd.setOutputs("out");
            sd.setGraphExecutionMode(lane.mode);
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);
            DspDiagnostics.clear();
            DspDiagnostics.setLevel(DspDiagnostics.LEVEL_DETAILED);

            final Map<String, INDArray> feed = new LinkedHashMap<>();
            feed.put("gate", gate);
            feed.put("up", up);
            final Supplier<INDArray> call = () -> sd.output(feed, "out").get("out").dup();
            assertMatchesNative(lane, comparison, context + " first run", expected,
                    lane.executeInLane(sd, call, context));
            lane.assertEmittedInLane(sd.dsp(), sd.getVariableOutputOp("out").opName(),
                    DspDiagnostics.getJsonReport(), context);
            for (int replay = 0; replay < REPLAYS; replay++) {
                assertMatchesNative(lane, comparison, context + " replay " + replay, expected, call.get());
            }
        } finally {
            restore.run();
            InferenceSession.setDynamicShapePlanEnabled(dsp);
        }
    }

    private static void assumeLaneTakes(LaneUnderTest lane, String row, DataType dtype) {
        assumeTrue(lane.takes(row, dtype),
                lane + " does not take " + row + " at " + dtype + ": " + lane.coverageCause(row, dtype));
    }

    /** True when {@code lane}'s registered arithmetic policy is VENDOR_DECIDES: the target's own code generator
     *  decides whether a product-fed sum contracts (the catalog's {@code ENGINE_FMA_POLICY} line). */
    private static boolean vendorDecidesContraction(LaneUnderTest lane) {
        final Matcher m = ENGINE_FMA_POLICY.matcher(TranscendentalUlp.inventoryReport());
        while (m.find()) {
            if (m.group(1).equals(lane.coverageEngineName)) return "VENDOR_DECIDES".equals(m.group(2));
        }
        return false;
    }

    /** True for a gelu program whose erf or tanh the lane evaluates with its target's own library, which the central
     *  ULP table bounds per (evaluator, op, dtype). */
    private static boolean evaluatesLeafWithItsOwnLibrary(LaneUnderTest lane, Variant variant, DataType dtype) {
        if (variant.leaf == null) return false;
        final String report = TranscendentalUlp.inventoryReport();
        final String evaluator = TranscendentalUlp.evaluatorOf(lane.coverageEngineName, report);
        return TranscendentalUlp.declared(evaluator, variant.leaf, dtype, report) != null;
    }

    /**
     * The lane's output against native's through the one declaration: the catalog's row-level bound on the lane for
     * the erf form and silu_and_mul (the row's own ExprGraph body, read by {@link KernelCatalogComparison}), and for
     * the tanh form, which the registry has no line for, the declared tanh bound of the lane's evaluator at the
     * output dtype. Without a declared bound the comparison is bit for bit.
     */
    private static void assertMatchesNative(LaneUnderTest lane, Variant variant, String context, INDArray expected,
                                            INDArray actual) {
        if (variant != Variant.GELU_TANH) {
            KernelCatalogComparison.assertLaneMatchesNative(lane, Collections.singletonList(variant.row), context,
                    expected, actual);
            return;
        }
        final String report = TranscendentalUlp.inventoryReport();
        final String evaluator = TranscendentalUlp.evaluatorOf(lane.coverageEngineName, report);
        final TranscendentalUlp.Declared declared =
                TranscendentalUlp.declared(evaluator, "tanh", expected.dataType(), report);
        if (declared == null) {
            KernelCatalogComparison.assertBitExact(context, expected, actual);
            return;
        }
        assertFalse(declared.inputDependent(), context + ": " + declared + " grows with the leaf's argument, "
                + "which this comparison does not hold");
        KernelCatalogComparison.assertNotSignificantBound(context, expected, actual, declared.ulp, 0.0, null);
    }
}
