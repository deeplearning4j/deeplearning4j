/* SPDX-License-Identifier: Apache-2.0 */
package org.eclipse.deeplearning4j.nd4j.linalg.ops;

import org.junit.jupiter.api.Test;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.indexing.INDArrayIndex;
import org.nd4j.linalg.indexing.NDArrayIndex;

import java.util.ArrayList;
import java.util.List;

import static org.junit.jupiter.api.Assertions.*;

/**
 * matrix_band_part (generic/linalg/matrix_band_part.cpp) declares every integer and floating input type and an
 * output of the input's type. The CPU and CUDA helpers keep diagonals [-lower, upper] of the last two dimensions
 * (a negative bound keeps that whole side) and zero the rest, reading and writing each operand through its own
 * strides: C/F order, offset and stepped views, a permuted batch axis, and in-place execution.
 */
class MatrixBandPartDtypeViewTest {
    private static final DataType[] TYPES = {DataType.BYTE, DataType.SHORT, DataType.INT, DataType.LONG,
            DataType.UBYTE, DataType.UINT16, DataType.UINT32, DataType.UINT64,
            DataType.HALF, DataType.BFLOAT16, DataType.FLOAT, DataType.DOUBLE};
    private static final long[][] BANDS = {{1, 2}, {0, 0}, {-1, 1}, {2, -1}, {-1, -1}};
    private static final int BATCH = 3, ROWS = 4, COLS = 5;
    /** Exact in every tested type, and distinct from both the payload and zero. */
    private static final double POISON = 99;
    private static final int MAX_REPORTED = 40;

    private enum Layout { CONTIGUOUS, STEPPED_VIEW, PERMUTED_BATCH, IN_PLACE }

    private enum BoundForm { INT_ARGS, INT_SCALARS, LONG_SCALARS }

    @Test
    void keepsTheBandForEveryDeclaredTypeLayoutAndBoundForm() {
        List<String> failures = new ArrayList<>();
        int cases = 0;
        for (DataType type : TYPES) {
            for (Layout layout : Layout.values()) {
                for (char inputOrder : new char[]{'c', 'f'}) {
                    for (char outputOrder : new char[]{'c', 'f'}) {
                        if (layout == Layout.IN_PLACE && outputOrder != inputOrder) continue;
                        for (long[] band : BANDS) {
                            for (BoundForm form : BoundForm.values()) {
                                runCase(type, layout, inputOrder, outputOrder, band, form, failures);
                                cases++;
                            }
                        }
                    }
                }
            }
        }
        final int total = cases;
        assertTrue(failures.isEmpty(), () -> failures.size() + " mismatching elements across " + total
                + " cases; first " + Math.min(MAX_REPORTED, failures.size()) + ":\n"
                + String.join("\n", failures.subList(0, Math.min(MAX_REPORTED, failures.size()))));
    }

    @Test
    void emptyBatchRunsForEveryType() {
        for (DataType type : TYPES) {
            INDArray input = Nd4j.create(type, 0, ROWS, COLS);
            INDArray output = Nd4j.create(type, 0, ROWS, COLS);
            Nd4j.getExecutioner().exec(DynamicCustomOp.builder("matrix_band_part")
                    .addInputs(input).addOutputs(output).addIntegerArguments(1, 2).build());
            assertTrue(output.isEmpty(), type + ": output must stay empty");
            assertArrayEquals(new long[]{0, ROWS, COLS}, output.shape(), type + ": output shape");
        }
    }

    /** The helpers copy elements of one type; a differently typed output would be a bit reinterpretation. */
    @Test
    void rejectsAnOutputOfADifferentTypeAndLeavesIt() {
        DataType[][] pairs = {{DataType.FLOAT, DataType.DOUBLE}, {DataType.INT, DataType.FLOAT},
                {DataType.HALF, DataType.BFLOAT16}, {DataType.UBYTE, DataType.BYTE}, {DataType.LONG, DataType.UINT64}};
        for (DataType[] pair : pairs) {
            INDArray input = payload(pair[0]);
            INDArray output = Nd4j.create(pair[1], new long[]{BATCH, ROWS, COLS}, 'c');
            output.assign(POISON);
            Throwable thrown = assertThrows(RuntimeException.class, () -> Nd4j.getExecutioner().exec(
                    DynamicCustomOp.builder("matrix_band_part").addInputs(input).addOutputs(output)
                            .addIntegerArguments(1, 1).build()), pair[0] + " -> " + pair[1]);
            assertErrorText(thrown, "matrix_band_part: output data type");
            for (long i = 0; i < output.length(); i++) {
                assertEquals(POISON, output.getDouble(i), pair[0] + " -> " + pair[1] + ": rejected output changed at " + i);
            }
        }
    }

    private static void runCase(DataType type, Layout layout, char inputOrder, char outputOrder, long[] band,
                                BoundForm form, List<String> failures) {
        String context = type + " " + layout + " " + inputOrder + "->" + outputOrder + " band(" + band[0] + ","
                + band[1] + ") " + form;
        Placed input = place(type, layout, inputOrder, true);
        input.view.assign(payload(type));
        Placed output = layout == Layout.IN_PLACE ? input : place(type, layout, outputOrder, false);
        if (layout != Layout.CONTIGUOUS) {
            assertTrue(input.view.offset() > 0 && output.view.offset() > 0, context + ": views must start past the base");
        }

        List<INDArray> inputs = new ArrayList<>();
        inputs.add(input.view);
        DynamicCustomOp.DynamicCustomOpsBuilder builder = DynamicCustomOp.builder("matrix_band_part");
        if (form == BoundForm.INT_ARGS) {
            builder.addIntegerArguments(band[0], band[1]);
        } else {
            DataType boundType = form == BoundForm.INT_SCALARS ? DataType.INT : DataType.LONG;
            inputs.add(Nd4j.scalar(boundType, band[0]));
            inputs.add(Nd4j.scalar(boundType, band[1]));
        }
        Nd4j.getExecutioner().exec(builder.addInputs(inputs.toArray(new INDArray[0])).addOutputs(output.view).build());

        for (int b = 0; b < BATCH; b++) {
            for (int r = 0; r < ROWS; r++) {
                for (int c = 0; c < COLS; c++) {
                    boolean outsideLower = band[0] >= 0 && r - c > band[0];
                    boolean outsideUpper = band[1] >= 0 && c - r > band[1];
                    double expected = outsideLower || outsideUpper ? 0 : value(b, r, c);
                    double actual = output.view.getDouble(b, r, c);
                    if (actual != expected) {
                        failures.add(context + ": output[" + b + "," + r + "," + c + "] = " + actual
                                + ", expected " + expected);
                    }
                    if (layout != Layout.IN_PLACE) {
                        double original = input.view.getDouble(b, r, c);
                        if (original != value(b, r, c)) {
                            failures.add(context + ": input[" + b + "," + r + "," + c + "] changed to " + original);
                        }
                    }
                }
            }
        }
        checkPoisonOutsideView(context + " output", output, failures);
        if (layout != Layout.IN_PLACE) {
            checkPoisonOutsideView(context + " input", input, failures);
        }
    }

    /** Every parent element the view does not cover must still hold the poison. */
    private static void checkPoisonOutsideView(String context, Placed placed, List<String> failures) {
        if (placed.parent == null) return;
        INDArray covered = Nd4j.create(DataType.DOUBLE, placed.parent.shape(), placed.parent.ordering());
        covered.get(placed.indices).assign(1);
        for (long i = 0; i < placed.parent.length(); i++) {
            if (covered.getDouble(i) == 0 && placed.parent.getDouble(i) != POISON) {
                failures.add(context + ": parent element " + i + " outside the view = " + placed.parent.getDouble(i));
            }
        }
    }

    /**
     * Logical shape [BATCH, ROWS, COLS] in every layout. View layouts use offset, stepped intervals of a poisoned
     * parent; PERMUTED_BATCH takes the view from a [rows, batch, cols] parent and permutes it so the batch axis is
     * not the outermost in memory. Input and output parents differ in shape so their strides differ.
     */
    private static Placed place(DataType type, Layout layout, char order, boolean input) {
        long[] parentShape;
        INDArrayIndex[] indices;
        switch (layout) {
            case CONTIGUOUS: {
                INDArray array = Nd4j.create(type, new long[]{BATCH, ROWS, COLS}, order);
                array.assign(POISON);
                return new Placed(null, array, null);
            }
            case STEPPED_VIEW:
            case IN_PLACE:
                parentShape = input ? new long[]{5, 9, 11} : new long[]{4, 9, 8};
                indices = input
                        ? new INDArrayIndex[]{NDArrayIndex.interval(1, 4), NDArrayIndex.interval(1, 2, 8),
                                NDArrayIndex.interval(1, 2, 11)}
                        : new INDArrayIndex[]{NDArrayIndex.interval(1, 4), NDArrayIndex.interval(0, 2, 8),
                                NDArrayIndex.interval(2, 7)};
                break;
            case PERMUTED_BATCH:
                parentShape = input ? new long[]{6, 4, 8} : new long[]{5, 5, 6};
                indices = input
                        ? new INDArrayIndex[]{NDArrayIndex.interval(1, 5), NDArrayIndex.interval(1, 4),
                                NDArrayIndex.interval(2, 7)}
                        : new INDArrayIndex[]{NDArrayIndex.interval(0, 4), NDArrayIndex.interval(2, 5),
                                NDArrayIndex.interval(1, 6)};
                break;
            default:
                throw new IllegalArgumentException("Unknown layout " + layout);
        }
        INDArray parent = Nd4j.create(type, parentShape, order);
        parent.assign(POISON);
        INDArray view = parent.get(indices);
        if (layout == Layout.PERMUTED_BATCH) view = view.permute(1, 0, 2);
        assertArrayEquals(new long[]{BATCH, ROWS, COLS}, view.shape(), layout + " view shape");
        return new Placed(parent, view, indices);
    }

    private static INDArray payload(DataType type) {
        double[] data = new double[BATCH * ROWS * COLS];
        for (int b = 0; b < BATCH; b++)
            for (int r = 0; r < ROWS; r++)
                for (int c = 0; c < COLS; c++)
                    data[(b * ROWS + r) * COLS + c] = value(b, r, c);
        return Nd4j.createFromArray(data).reshape('c', BATCH, ROWS, COLS).castTo(type);
    }

    /** Non-zero, at most 70: exact in INT8 through BFLOAT16, so any zeroed or misplaced element is visible. */
    private static double value(int batch, int row, int column) {
        return 1 + 25 * batch + 5 * row + column;
    }

    private static void assertErrorText(Throwable thrown, String expected) {
        StringBuilder text = new StringBuilder();
        Throwable current = thrown;
        for (int depth = 0; current != null && depth < 16; depth++) {
            text.append(current.getClass().getName()).append(": ").append(current.getMessage()).append('\n');
            current = current.getCause() == current ? null : current.getCause();
        }
        assertTrue(text.toString().contains(expected), () -> "expected the op error '" + expected + "' in:\n" + text);
    }

    private static final class Placed {
        final INDArray parent;
        final INDArray view;
        final INDArrayIndex[] indices;

        Placed(INDArray parent, INDArray view, INDArrayIndex[] indices) {
            this.parent = parent;
            this.view = view;
            this.indices = indices;
        }
    }
}
