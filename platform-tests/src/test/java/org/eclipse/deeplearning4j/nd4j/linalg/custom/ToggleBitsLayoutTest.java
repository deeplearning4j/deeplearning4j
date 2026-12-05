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
package org.eclipse.deeplearning4j.nd4j.linalg.custom;

import org.junit.jupiter.api.Tag;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.execution.DspPlanAssertions;
import org.nd4j.autodiff.samediff.execution.PlanPhase;
import org.nd4j.autodiff.samediff.internal.InferenceSession;
import org.nd4j.common.tests.tags.NativeTag;
import org.nd4j.common.tests.tags.TagNames;
import org.nd4j.linalg.BaseNd4jTestWithBackends;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.custom.BitCast;
import org.nd4j.linalg.api.ops.custom.ToggleBits;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.factory.Nd4jBackend;
import org.nd4j.linalg.indexing.NDArrayIndex;

import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.fail;

/**
 * {@code toggle_bits} is {@code ~x} at the input's own storage width, for every integer type and every operand
 * layout (INC-0a1b63698a61).
 *
 * <p>Each input is written element by element on the host ({@code putScalar}) and never touched by a device op
 * before the call. A launcher that reads the device buffer without {@code NDArray::prepareSpecialUse} therefore
 * computes {@code ~} of a stale or zero buffer, the all-ones signature the KernelSpec gate showed on CUDA. A
 * launcher that writes without {@code registerSpecialUse} leaves the host copy stale for the read-back. A kernel
 * that indexes both operands by the bare linear index gets every view, F-order and transposed case wrong.
 *
 * <p>Two paths: the Java executioner ({@link #javaExec}), and a SameDiff graph executed by the DSP native plan
 * ({@link #dspNativePlan}), whose C++-direct slot call has no Java-side operand synchronization to mask a
 * launcher defect. The expected value is computed here from the known input values, never from a native result.
 */
@NativeTag
@Tag(TagNames.SMOKE)
public class ToggleBitsLayoutTest extends BaseNd4jTestWithBackends {

    private static final DataType[] TYPES = {
            DataType.BYTE, DataType.SHORT, DataType.INT, DataType.LONG,
            DataType.UBYTE, DataType.UINT16, DataType.UINT32, DataType.UINT64};
    private static final int ROWS = 4;
    private static final int COLS = 6;
    private static final int DSP_ITERATIONS = 6;

    enum Layout {DENSE_C, DENSE_F, STEPPED_VIEW, OFFSET_VIEW, TRANSPOSED_VIEW, F_ORDER_OUTPUT, IN_PLACE_STEPPED_VIEW}

    public static Stream<Arguments> javaCases() {
        List<Arguments> arguments = new ArrayList<>();
        for (Nd4jBackend backend : BaseNd4jTestWithBackends.BACKENDS)
            for (DataType type : TYPES)
                for (Layout layout : Layout.values())
                    arguments.add(Arguments.of(type + "/" + layout, backend, type, layout));
        return arguments.stream();
    }

    public static Stream<Arguments> dspCases() {
        List<Arguments> arguments = new ArrayList<>();
        for (Nd4jBackend backend : BaseNd4jTestWithBackends.BACKENDS)
            for (DataType type : TYPES)
                for (Layout layout : new Layout[]{Layout.DENSE_C, Layout.TRANSPOSED_VIEW})
                    arguments.add(Arguments.of(type + "/" + layout + "/DSP", backend, type, layout));
        return arguments.stream();
    }

    @ParameterizedTest(name = "{0}")
    @MethodSource("javaCases")
    public void javaExec(String name, Nd4jBackend backend, DataType type, Layout layout) {
        Operand operand = operand(type, layout, 0);
        INDArray out = layout == Layout.IN_PLACE_STEPPED_VIEW ? operand.view
                : Nd4j.create(type, new long[]{ROWS, COLS}, layout == Layout.F_ORDER_OUTPUT ? 'f' : 'c');
        Nd4j.exec(new ToggleBits(operand.view, out));
        assertToggled(name, type, operand.values, out);

        if (layout == Layout.IN_PLACE_STEPPED_VIEW) {
            // the elements of the base array outside the view are not the op's to write
            long[] base = bitsOf(operand.base, type);
            for (int k = 0; k < base.length; k++) {
                if (!operand.inView[k] && (base[k] & mask(type)) != (operand.baseValues[k] & mask(type)))
                    fail(name + ": base element " + k + " outside the view changed from " + operand.baseValues[k]
                            + " to " + base[k]);
            }
        } else {
            // the involution: toggling the result again gives back the input
            INDArray twice = Nd4j.create(type, new long[]{ROWS, COLS}, 'c');
            Nd4j.exec(new ToggleBits(out, twice));
            assertBits(name + " (toggled twice)", type, operand.values, twice);
        }
    }

    @ParameterizedTest(name = "{0}")
    @MethodSource("dspCases")
    public void dspNativePlan(String name, Nd4jBackend backend, DataType type, Layout layout) {
        final boolean previousDsp = InferenceSession.isDynamicShapePlanEnabled();
        try (SameDiff sd = SameDiff.create()) {
            InferenceSession.setDynamicShapePlanEnabled(true);
            SDVariable in = sd.placeHolder("in", type, ROWS, COLS);
            SDVariable out = new ToggleBits(sd, in).outputVariable();
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);
            // Fresh host-written values every call: warmup, freeze and replay calls all have to read this call's
            // input, not a device copy left over from an earlier one.
            for (int it = 0; it < DSP_ITERATIONS; it++) {
                Operand operand = operand(type, layout, it);
                INDArray result = sd.output(Collections.singletonMap("in", operand.view), out.name()).get(out.name());
                assertToggled(name + " iteration=" + it, type, operand.values, result);
            }
            // The later calls must have run on the frozen plan, where NativeDynamicShapePlan::needsSync() is false
            // and no SlotSyncGuard brackets the slot: the path on which only the helper's own bracket is coherence.
            DspPlanAssertions.assertPhaseReached(sd, PlanPhase.SHAPES_FROZEN, name);
        } finally {
            InferenceSession.setDynamicShapePlanEnabled(previousDsp);
        }
    }

    /** An operand of {@code layout}, its row-major expected input values, and the base array it views. */
    private static final class Operand {
        final INDArray view;
        final long[] values;
        final INDArray base;
        final long[] baseValues;
        final boolean[] inView;

        Operand(INDArray view, long[] values, INDArray base, long[] baseValues, boolean[] inView) {
            this.view = view;
            this.values = values;
            this.base = base;
            this.baseValues = baseValues;
            this.inView = inView;
        }
    }

    private static Operand operand(DataType type, Layout layout, int iteration) {
        final int baseRows;
        final int baseCols;
        switch (layout) {
            case STEPPED_VIEW:
            case IN_PLACE_STEPPED_VIEW:
            case OFFSET_VIEW:
                baseRows = 2 * ROWS;
                baseCols = 2 * COLS;
                break;
            case TRANSPOSED_VIEW:
                baseRows = COLS;
                baseCols = ROWS;
                break;
            default:
                baseRows = ROWS;
                baseCols = COLS;
        }
        INDArray base = Nd4j.create(type, new long[]{baseRows, baseCols}, layout == Layout.DENSE_F ? 'f' : 'c');
        long[] baseValues = new long[baseRows * baseCols];
        for (int r = 0; r < baseRows; r++) {
            for (int c = 0; c < baseCols; c++) {
                long value = value(type, r * baseCols + c, iteration);
                baseValues[r * baseCols + c] = value;
                base.putScalar(new long[]{r, c}, value);
            }
        }
        INDArray view;
        switch (layout) {
            case STEPPED_VIEW:
            case IN_PLACE_STEPPED_VIEW:
                view = base.get(NDArrayIndex.interval(0, 2, baseRows), NDArrayIndex.interval(1, 2, baseCols));
                break;
            case OFFSET_VIEW:
                view = base.get(NDArrayIndex.interval(1, 1 + ROWS), NDArrayIndex.interval(2, 2 + COLS));
                break;
            case TRANSPOSED_VIEW:
                view = base.transpose();
                break;
            default:
                view = base;
        }
        long[] values = new long[ROWS * COLS];
        boolean[] inView = new boolean[baseRows * baseCols];
        for (int i = 0; i < ROWS; i++) {
            for (int j = 0; j < COLS; j++) {
                int[] rc = baseCoordinates(layout, i, j);
                int k = rc[0] * baseCols + rc[1];
                values[i * COLS + j] = baseValues[k];
                inView[k] = true;
            }
        }
        assertEquals(ROWS, view.rows(), layout + ": view rows");
        assertEquals(COLS, view.columns(), layout + ": view columns");
        return new Operand(view, values, base, baseValues, inView);
    }

    /** The base-array coordinates of view element (i, j), from the view's own construction above. */
    private static int[] baseCoordinates(Layout layout, int i, int j) {
        switch (layout) {
            case STEPPED_VIEW:
            case IN_PLACE_STEPPED_VIEW:
                return new int[]{2 * i, 2 * j + 1};
            case OFFSET_VIEW:
                return new int[]{i + 1, j + 2};
            case TRANSPOSED_VIEW:
                return new int[]{j, i};
            default:
                return new int[]{i, j};
        }
    }

    /**
     * Distinct per element and per iteration, inside every tested type's range (the largest base has 96 elements):
     * signed types straddle zero so the sign bit is exercised both ways, unsigned types start at zero.
     */
    private static long value(DataType type, int index, int iteration) {
        long v = (index + 7L * iteration) % 120;
        return type.isSigned() ? v - 60 : v;
    }

    /** All ones across the type's storage width. */
    private static long mask(DataType type) {
        int bits = type.width() * 8;
        return bits == 64 ? -1L : (1L << bits) - 1;
    }

    private static void assertToggled(String context, DataType type, long[] inputs, INDArray actual) {
        long[] expected = new long[inputs.length];
        for (int k = 0; k < inputs.length; k++) expected[k] = ~inputs[k];
        assertBits(context, type, expected, actual);
    }

    private static void assertBits(String context, DataType type, long[] expected, INDArray actual) {
        assertEquals(type, actual.dataType(), context + ": dtype");
        long[] bits = bitsOf(actual, type);
        long mask = mask(type);
        StringBuilder report = new StringBuilder();
        int mismatches = 0;
        for (int k = 0; k < expected.length; k++) {
            if ((bits[k] & mask) != (expected[k] & mask) && mismatches++ < 8) {
                report.append("\n  [").append(k).append("] expected=0x").append(Long.toHexString(expected[k] & mask))
                        .append(" actual=0x").append(Long.toHexString(bits[k] & mask));
            }
        }
        if (mismatches > 0) fail(context + ": " + mismatches + "/" + expected.length + " elements differ:" + report);
    }

    /**
     * Row-major storage bits of {@code array}, sign-extended into a long. An unsigned type is read through
     * {@code bitcast} to its same-width signed twin (bits kept; {@code BitCastEqualWidthTest}-style guarantee), so
     * a UINT64 above Long.MAX_VALUE is never read as a clamped number.
     */
    private static long[] bitsOf(INDArray array, DataType type) {
        INDArray dense = array.dup('c');
        DataType signed = signedTwin(type);
        if (signed != type) {
            INDArray reinterpreted = Nd4j.create(signed, dense.shape(), 'c');
            Nd4j.exec(new BitCast(dense, signed, reinterpreted));
            dense = reinterpreted;
        }
        return dense.castTo(DataType.LONG).data().asLong();
    }

    private static DataType signedTwin(DataType type) {
        switch (type) {
            case UBYTE:
                return DataType.BYTE;
            case UINT16:
                return DataType.SHORT;
            case UINT32:
                return DataType.INT;
            case UINT64:
                return DataType.LONG;
            default:
                return type;
        }
    }

    @Override
    public char ordering() {
        return 'c';
    }
}
