/* SPDX-License-Identifier: Apache-2.0 */
package org.eclipse.deeplearning4j.nd4j.autodiff.samediff;

import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.api.ops.OpContext;
import org.nd4j.linalg.api.ops.executioner.OpExecutioner;
import org.nd4j.linalg.factory.Nd4j;

import java.util.ArrayList;
import java.util.List;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * The integer arguments native narrows to int before it reads them, held to the rotation rows {@code rope},
 * {@code rope_bp}, {@code fused_rope} and {@code fused_rope_bp}.
 *
 * <p>Native reads {@code int ropeType = INT_ARG(0)} and {@code int rotaryDims = INT_ARG(2)} in all four ops, and
 * {@code int positionOffset = INT_ARG(1)} in the two backward ones (the forward ops read the offset as the 64-bit
 * {@code LongType} the row's contract does). The contract reads every iArg at 64 bits, so an iArg that does not fit an
 * int is another rotation to native than the one the row states: a ropeType of 2^32 + 1 is the interleaved layout
 * there, and the contract would have stated the split-half one. The describer declines such a call, so native runs it.
 * The class checks, on the backend-free reference lane:
 * <ul>
 *   <li>an iArg that does not fit an int declines with the reason that names its ordinal, and native runs the call;</li>
 *   <li>an iArg that fits an int is never declined by that reason, and neither is the forward ops' 64-bit offset.</li>
 * </ul>
 */
class RotationIArgNarrowingTest {

    private static final String[] ROWS = {"rope", "rope_bp", "fused_rope", "fused_rope_bp"};

    /** Values whose int differs from them, per iArg ordinal. Each narrows to a rotation native can run: ropeType 1 or a
     *  negative type, an even rotaryDims below the head width of 8 or a nonpositive one (the whole head), any offset. */
    private static final long[][] NARROWED = {
            {(1L << 32) + 1, -(1L << 32) + 1, Long.MIN_VALUE + 1, 1L << 31, Long.MAX_VALUE},
            {(1L << 32) + 3, -(1L << 32) + 3, Long.MIN_VALUE + 3, -(1L << 31) - 1, Long.MAX_VALUE},
            {(1L << 32) + 4, -(1L << 32) + 4, Long.MIN_VALUE + 4, 1L << 31, Long.MAX_VALUE}};

    /** Values that fit an int, per iArg ordinal: the documented ones, a negative, and both int extremes. */
    private static final long[][] IN_RANGE = {
            {0L, 1L, 2L, -1L, Integer.MAX_VALUE, Integer.MIN_VALUE},
            {0L, 5L, -3L, Integer.MAX_VALUE, Integer.MIN_VALUE},
            {0L, 4L, 6L, -2L, Integer.MAX_VALUE, Integer.MIN_VALUE}};

    /** The 64-bit values the forward ops' offset takes, which no narrowing guard may decline. */
    private static final long[] FORWARD_OFFSETS = {(1L << 32) + 3, Long.MAX_VALUE, Long.MIN_VALUE};

    private static boolean backward(String row) {
        return row.endsWith("_bp");
    }

    private static INDArray operand() {
        final double[] values = new double[64];
        for (int i = 0; i < values.length; i++) values[i] = Math.sin(i * 0.37) * 3.0;
        return Nd4j.createFromArray(values).reshape(1, 4, 2, 8).castTo(DataType.FLOAT);
    }

    /** The row's eager op over a [1, 4, 2, 8] operand (the backward rows' data is input 1, beside the forward input)
     *  with iArgs [ropeType, positionOffset, rotaryDims]. */
    private static DynamicCustomOp rotation(String row, long ropeType, long positionOffset, long rotaryDims) {
        final DynamicCustomOp.DynamicCustomOpsBuilder builder = DynamicCustomOp.builder(row);
        builder.addInputs(operand());
        if (backward(row)) builder.addInputs(operand());
        return builder.addIntegerArguments(ropeType, positionOffset, rotaryDims)
                .addFloatingPointArguments(10000.0, 1.0).build();
    }

    /** The call with {@code value} as iArg {@code ordinal} and the sample's neutral value (0) for the other two. */
    private static DynamicCustomOp rotationWith(String row, int ordinal, long value) {
        final long[] iArgs = new long[3];
        iArgs[ordinal] = value;
        return rotation(row, iArgs[0], iArgs[1], iArgs[2]);
    }

    /** The reference lane's verdict for {@code op}: {@code ""} when it evaluated, else why it did not. */
    private static String referenceVerdict(DynamicCustomOp op) {
        final OpContext opContext = KernelCatalogConstruction.eagerContextWithOutputs(op);
        try {
            return Nd4j.getNativeOps().evaluateOpOnReferenceLane(null, op.opHash(), opContext.contextPointer());
        } finally {
            try {
                opContext.close();
            } catch (Exception e) {
                throw new RuntimeException("failed to close the reference-lane OpContext", e);
            }
        }
    }

    private static boolean declines(String verdict) {
        return verdict.startsWith("NO_PROGRAM") || verdict.startsWith("REFERENCE_DECLINES:")
                || verdict.startsWith("REJECTED:");
    }

    private static Stream<Arguments> cells(boolean narrowed) {
        final List<Arguments> cells = new ArrayList<>();
        for (String row : ROWS) {
            for (int ordinal = 0; ordinal < 3; ordinal++) {
                // The forward ops read the offset at 64 bits, so no value of it is narrowed there.
                if (ordinal == 1 && !backward(row) && narrowed) continue;
                for (long value : narrowed ? NARROWED[ordinal] : IN_RANGE[ordinal]) {
                    cells.add(Arguments.of(row, ordinal, value));
                }
            }
        }
        return cells.stream();
    }

    static Stream<Arguments> narrowedCells() {
        return cells(true);
    }

    static Stream<Arguments> inRangeCells() {
        return cells(false);
    }

    static Stream<Arguments> forwardOffsetCells() {
        final List<Arguments> cells = new ArrayList<>();
        for (String row : ROWS) {
            if (backward(row)) continue;
            for (long value : FORWARD_OFFSETS) cells.add(Arguments.of(row, value));
        }
        return cells.stream();
    }

    @ParameterizedTest(name = "{0} iArg {1} = {2}")
    @MethodSource("narrowedCells")
    void anIArgThatDoesNotFitAnIntDeclinesAndNativeRunsTheCall(String row, int ordinal, long value) {
        final String context = row + " iArg " + ordinal + " = " + value;
        final String verdict = referenceVerdict(rotationWith(row, ordinal, value));
        assertTrue(declines(verdict), context + ": native narrows this iArg to int, so the row has no program for it, "
                + "got '" + verdict + "'");
        assertTrue(verdict.contains("narrows iArg " + ordinal), context + ": the reason names the iArg, got '"
                + verdict + "'");
        // Vulkan is a device-only descriptor backend: eager Nd4j.exec runs exclusively through the KernelSpec lane
        // (never a separate CPU/CUDA native op body), so a declined narrowed iArg has no native fallback there.
        if (Nd4j.getExecutioner().type() != OpExecutioner.ExecutionerType.VULKAN) {
            final INDArray[] ran = Nd4j.exec(rotationWith(row, ordinal, value));
            assertArrayEquals(new long[] {1, 4, 2, 8}, ran[0].shape(), context + ": native runs the call the row declined");
        }
    }

    @ParameterizedTest(name = "{0} iArg {1} = {2}")
    @MethodSource("inRangeCells")
    void anIArgThatFitsAnIntIsNotDeclinedForNarrowing(String row, int ordinal, long value) {
        final String context = row + " iArg " + ordinal + " = " + value;
        final String verdict = referenceVerdict(rotationWith(row, ordinal, value));
        assertFalse(verdict.contains("narrows iArg"), context + ": an int-sized iArg is native's own value, got '"
                + verdict + "'");
    }

    @ParameterizedTest(name = "{0} offset = {1}")
    @MethodSource("forwardOffsetCells")
    void theForwardOpsOffsetIsReadAt64BitsSoItIsNeverDeclinedForNarrowing(String row, long offset) {
        final String context = row + " offset " + offset;
        final String verdict = referenceVerdict(rotationWith(row, 1, offset));
        assertFalse(verdict.contains("narrows iArg"), context + ": native reads the forward offset as a LongType, got '"
                + verdict + "'");
    }
}
