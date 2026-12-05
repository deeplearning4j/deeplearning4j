/* SPDX-License-Identifier: Apache-2.0 */
package org.eclipse.deeplearning4j.nd4j.linalg.ops;

import org.junit.jupiter.api.Test;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.iter.NdIndexIterator;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.indexing.INDArrayIndex;
import org.nd4j.linalg.indexing.NDArrayIndex;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;

import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Ops whose DECLARE_TYPES admit every type their CPU and CUDA helpers dispatch over (SD_COMMON_TYPES, BOOL
 * included): split, split_v, unstack, mirror_pad, triu and triu_bp are pure copies or masked copies, so every
 * declared type must produce exactly the elements a DOUBLE run (or a direct index computation) produces. The
 * same-type reductions reduce BOOL as OR (sum, max) and AND (prod, min), and the float reductions (mean, norms,
 * moments) take a BOOL input like any integer input. Inputs cover C and F order and offset views, including the
 * CPU split fast path, which must not treat an offset view with unit axis stride as fully contiguous.
 */
class DeclaredBoolAndIntegerDtypeCoverageTest {
    private static final DataType[] TYPES = {DataType.BOOL, DataType.BYTE, DataType.SHORT, DataType.INT,
            DataType.LONG, DataType.UBYTE, DataType.UINT16, DataType.UINT32, DataType.UINT64, DataType.HALF,
            DataType.BFLOAT16, DataType.FLOAT, DataType.DOUBLE};
    private static final int MAX_REPORTED = 40;

    private enum Layout { C, F, OFFSET_VIEW, STEPPED_VIEW }

    @Test
    void splitAndSplitVCopyEveryDeclaredTypeAndLayout() {
        List<String> failures = new ArrayList<>();
        for (DataType type : TYPES) {
            for (Layout layout : Layout.values()) {
                INDArray input = place(payload(type, 4, 6), layout);
                String context = type + " " + layout;

                INDArray[] rows = exec("split", new INDArray[]{input}, 2, 0);
                for (int k = 0; k < 2; k++) {
                    compare(context + " split axis 0 [" + k + "]", rows[k],
                            input.get(NDArrayIndex.interval(2 * k, 2 * k + 2), NDArrayIndex.all()), failures);
                }
                INDArray[] columns = exec("split", new INDArray[]{input}, 3, 1);
                for (int k = 0; k < 3; k++) {
                    compare(context + " split axis 1 [" + k + "]", columns[k],
                            input.get(NDArrayIndex.all(), NDArrayIndex.interval(2 * k, 2 * k + 2)), failures);
                }

                long[] rowSizes = {1, 3};
                INDArray[] rowChunks = exec("split_v",
                        new INDArray[]{input, Nd4j.createFromArray(1, 3)}, 0);
                checkSplitV(context + " split_v axis 0", input, rowChunks, rowSizes, 0, failures);
                long[] columnSizes = {2, 1, 3};
                INDArray[] columnChunks = exec("split_v",
                        new INDArray[]{input, Nd4j.createFromArray(2L, 1L, 3L)}, 1);
                checkSplitV(context + " split_v axis 1", input, columnChunks, columnSizes, 1, failures);
            }
        }
        report(failures);
    }

    @Test
    void unstackCopiesEveryDeclaredTypeAndLayout() {
        List<String> failures = new ArrayList<>();
        for (DataType type : TYPES) {
            for (Layout layout : Layout.values()) {
                INDArray input = place(payload(type, 3, 4), layout);
                String context = type + " " + layout;
                INDArray[] rows = exec("unstack", new INDArray[]{input}, 0);
                checkCount(context + " unstack axis 0", rows, 3, failures);
                for (int i = 0; i < Math.min(3, rows.length); i++) {
                    compare(context + " unstack axis 0 [" + i + "]", rows[i],
                            input.get(NDArrayIndex.point(i), NDArrayIndex.all()), failures);
                }
                INDArray[] columns = exec("unstack", new INDArray[]{input}, 1);
                checkCount(context + " unstack axis 1", columns, 4, failures);
                for (int i = 0; i < Math.min(4, columns.length); i++) {
                    compare(context + " unstack axis 1 [" + i + "]", columns[i],
                            input.get(NDArrayIndex.all(), NDArrayIndex.point(i)), failures);
                }
            }
        }
        report(failures);
    }

    /**
     * Paddings come as one [rank, 2] row per dimension, or as a rank-1 [left, right] pair applied to every
     * dimension; [1, n] matrices and true vectors take the same contract.
     */
    @Test
    void mirrorPadGathersEveryDeclaredTypeLayoutAndPaddingForm() {
        List<String> failures = new ArrayList<>();
        for (DataType type : TYPES) {
            for (Layout layout : Layout.values()) {
                INDArray matrix = place(payload(type, 3, 4), layout);
                for (int mode = 0; mode <= 1; mode++) {
                    checkMirrorPad(type + " " + layout + " [3,4]", matrix,
                            new long[][]{{1, 2}, {2, 1}}, false, mode, failures);
                    checkMirrorPad(type + " " + layout + " [3,4] rank-1 paddings", matrix,
                            new long[][]{{1, 2}, {1, 2}}, true, mode, failures);
                }
                INDArray row = place(payload(type, 1, 5), layout);
                checkMirrorPad(type + " " + layout + " [1,5]", row, new long[][]{{0, 0}, {2, 1}}, false, 0, failures);
                checkMirrorPad(type + " " + layout + " [1,5]", row, new long[][]{{1, 1}, {2, 2}}, false, 1, failures);
            }
            INDArray vector = payload(type, 1, 5).reshape(5);
            for (int mode = 0; mode <= 1; mode++) {
                checkMirrorPad(type + " vector", vector, new long[][]{{2, 1}}, false, mode, failures);
                checkMirrorPad(type + " vector rank-1 paddings", vector, new long[][]{{2, 1}}, true, mode, failures);
            }
        }
        report(failures);
    }

    @Test
    void triuAndTriuBpMatchTheDoubleRunForEveryDeclaredType() {
        List<String> failures = new ArrayList<>();
        for (DataType type : TYPES) {
            for (Layout layout : Layout.values()) {
                INDArray input = place(payload(type, 4, 5), layout);
                // BOOL has no arithmetic and unsigned types cannot hold the negation: both take shifted values.
                INDArray gradO = type == DataType.BOOL || isUnsigned(type)
                        ? place(shifted(type, 4, 5), layout)
                        : place(payload(type, 4, 5).rsub(0), layout);
                for (int diag = -1; diag <= 1; diag++) {
                    String context = type + " " + layout + " diag " + diag;
                    INDArray forward = exec("triu", new INDArray[]{input}, diag)[0];
                    INDArray forwardRef = exec("triu", new INDArray[]{input.castTo(DataType.DOUBLE)}, diag)[0]
                            .castTo(type);
                    compare(context + " triu", forward, forwardRef, failures);

                    INDArray backward = exec("triu_bp", new INDArray[]{input, gradO}, diag)[0];
                    INDArray backwardRef = exec("triu_bp", new INDArray[]{input.castTo(DataType.DOUBLE),
                            gradO.castTo(DataType.DOUBLE)}, diag)[0].castTo(type);
                    compare(context + " triu_bp", backward, backwardRef, failures);
                }
            }
        }
        report(failures);
    }

    /** reduce_sum/max over BOOL is OR and reduce_prod/min is AND: max/min of the same 0/1 values in DOUBLE. */
    @Test
    void boolSameReductionsAreOrAndAnd() {
        String[][] opAndReference = {{"reduce_sum", "reduce_max"}, {"reduce_max", "reduce_max"},
                {"reduce_prod", "reduce_min"}, {"reduce_min", "reduce_min"}};
        long[][] dimSets = {{}, {0}, {1}, {0, 1}};
        List<String> failures = new ArrayList<>();
        for (INDArray input : boolInputs()) {
            for (String[] pair : opAndReference) {
                for (long[] dims : dimSets) {
                    for (boolean keepDims : new boolean[]{false, true}) {
                        String context = pair[0] + " dims " + Arrays.toString(dims) + " keepDims " + keepDims
                                + " input " + Arrays.toString(input.shape()) + " " + input.ordering()
                                + " offset " + input.offset();
                        INDArray actual = reduce(pair[0], input, dims, keepDims);
                        INDArray expected = reduce(pair[1], input.castTo(DataType.DOUBLE), dims, keepDims)
                                .castTo(DataType.BOOL);
                        compare(context, actual, expected, failures);
                    }
                }
            }
        }
        report(failures);
    }

    /** Float reductions and moments of a BOOL input equal those of the same 0/1 values in FLOAT. */
    @Test
    void boolInputFloatReductionsAndMomentsMatchFloatInput() {
        String[] ops = {"reduce_mean", "reduce_norm1", "reduce_norm2", "reduce_sqnorm", "reduce_norm_max"};
        long[][] dimSets = {{}, {0}, {1}};
        List<String> failures = new ArrayList<>();
        for (INDArray input : boolInputs()) {
            INDArray asFloat = input.castTo(DataType.FLOAT);
            for (long[] dims : dimSets) {
                String where = " dims " + Arrays.toString(dims) + " input " + Arrays.toString(input.shape()) + " "
                        + input.ordering() + " offset " + input.offset();
                for (String op : ops) {
                    compareClose(op + where, reduce(op, input, dims, false), reduce(op, asFloat, dims, false),
                            failures);
                }
                INDArray[] moments = exec("moments", new INDArray[]{input}, dims);
                INDArray[] momentsRef = exec("moments", new INDArray[]{asFloat}, dims);
                compareClose("moments mean" + where, moments[0], momentsRef[0], failures);
                compareClose("moments variance" + where, moments[1], momentsRef[1], failures);
            }
        }
        report(failures);
    }

    private static void checkSplitV(String context, INDArray input, INDArray[] chunks, long[] sizes, int axis,
                                    List<String> failures) {
        checkCount(context, chunks, sizes.length, failures);
        long start = 0;
        for (int k = 0; k < Math.min(sizes.length, chunks.length); k++) {
            INDArrayIndex range = NDArrayIndex.interval(start, start + sizes[k]);
            INDArray expected = axis == 0 ? input.get(range, NDArrayIndex.all())
                    : input.get(NDArrayIndex.all(), range);
            compare(context + " [" + k + "]", chunks[k], expected, failures);
            start += sizes[k];
        }
    }

    private static void checkMirrorPad(String context, INDArray input, long[][] paddings, boolean rank1Paddings,
                                       int mode, List<String> failures) {
        int rank = input.rank();
        for (DataType paddingType : new DataType[]{DataType.INT, DataType.LONG}) {
            INDArray padArray = rank1Paddings
                    ? Nd4j.createFromArray(paddings[0]).castTo(paddingType)
                    : Nd4j.createFromArray(paddings).castTo(paddingType);
            String where = context + " " + (mode == 0 ? "REFLECT" : "SYMMETRIC") + " paddings "
                    + Arrays.deepToString(paddings) + (rank1Paddings ? " as rank-1 " : " ") + paddingType;
            INDArray output = exec("mirror_pad", new INDArray[]{input, padArray}, mode)[0];

            long[] expectedShape = new long[rank];
            for (int d = 0; d < rank; d++) {
                long[] pad = rank1Paddings ? paddings[0] : paddings[d];
                expectedShape[d] = input.size(d) + pad[0] + pad[1];
            }
            if (output.dataType() != input.dataType() || !Arrays.equals(expectedShape, output.shape())) {
                failures.add(where + ": got " + output.dataType() + Arrays.toString(output.shape()) + ", expected "
                        + input.dataType() + Arrays.toString(expectedShape));
                continue;
            }
            NdIndexIterator coordinates = new NdIndexIterator('c', expectedShape);
            while (coordinates.hasNext()) {
                long[] out = coordinates.next();
                long[] in = new long[rank];
                for (int d = 0; d < rank; d++) {
                    long left = rank1Paddings ? paddings[0][0] : paddings[d][0];
                    long n = input.size(d);
                    long i = out[d] - left;
                    if (i < 0) i = mode == 0 ? -i : -i - 1;
                    else if (i >= n) i = mode == 0 ? 2 * (n - 1) - i : 2 * n - 1 - i;
                    in[d] = i;
                }
                double expected = input.getDouble(in);
                double actual = output.getDouble(out);
                if (actual != expected) {
                    failures.add(where + ": output" + Arrays.toString(out) + " = " + actual + ", expected input"
                            + Arrays.toString(in) + " = " + expected);
                }
            }
        }
    }

    /**
     * A [5, 8] BOOL pattern with an all-true row, an all-false row and mixed rows, in C and F order, transposed,
     * as an offset view and as single-row views (all true, all false).
     */
    private static List<INDArray> boolInputs() {
        double[][] bits = new double[5][8];
        for (int r = 0; r < 5; r++) {
            for (int c = 0; c < 8; c++) {
                bits[r][c] = r == 0 ? 1 : r == 1 ? 0 : ((r * 31 + c * 17) % 3 != 0 ? 1 : 0);
            }
        }
        INDArray base = Nd4j.createFromArray(bits).castTo(DataType.BOOL);
        List<INDArray> inputs = new ArrayList<>();
        inputs.add(base);
        inputs.add(base.dup('f'));
        inputs.add(base.transpose());
        inputs.add(place(base, Layout.OFFSET_VIEW));
        inputs.add(place(base, Layout.STEPPED_VIEW));
        inputs.add(base.get(NDArrayIndex.interval(0, 1), NDArrayIndex.all()));
        inputs.add(base.get(NDArrayIndex.interval(1, 2), NDArrayIndex.all()));
        return inputs;
    }

    private static INDArray reduce(String op, INDArray input, long[] dims, boolean keepDims) {
        return Nd4j.exec(DynamicCustomOp.builder(op).addInputs(input).addIntegerArguments(dims)
                .addBooleanArguments(keepDims).build())[0];
    }

    private static INDArray[] exec(String op, INDArray[] inputs, long... iArgs) {
        return Nd4j.exec(DynamicCustomOp.builder(op).addInputs(inputs).addIntegerArguments(iArgs).build());
    }

    /**
     * The same logical [rows, cols] values in the requested layout. View layouts take an offset (and stepped)
     * window of a larger C-order parent, so the axis stride can be 1 while the array is not contiguous.
     */
    private static INDArray place(INDArray values, Layout layout) {
        long rows = values.size(0), cols = values.size(1);
        switch (layout) {
            case C:
                return values.dup('c');
            case F:
                return values.dup('f');
            case OFFSET_VIEW: {
                INDArray parent = Nd4j.create(values.dataType(), new long[]{rows + 3, cols + 4}, 'c');
                INDArray view = parent.get(NDArrayIndex.interval(1, 1 + rows), NDArrayIndex.interval(2, 2 + cols));
                view.assign(values);
                return view;
            }
            case STEPPED_VIEW: {
                INDArray parent = Nd4j.create(values.dataType(), new long[]{2 * rows + 1, 2 * cols + 1}, 'c');
                INDArray view = parent.get(NDArrayIndex.interval(1, 2, 2 * rows + 1),
                        NDArrayIndex.interval(1, 2, 2 * cols + 1));
                view.assign(values);
                return view;
            }
            default:
                throw new IllegalArgumentException("Unknown layout " + layout);
        }
    }

    /** Values 0..10 (zeros included, so BOOL holds both states), exact in every tested type. */
    private static INDArray payload(DataType type, int rows, int cols) {
        double[][] data = new double[rows][cols];
        for (int r = 0; r < rows; r++)
            for (int c = 0; c < cols; c++)
                data[r][c] = ((r * cols + c) * 7 + 3) % 11;
        return Nd4j.createFromArray(data).castTo(type);
    }

    /** A second operand with a different zero pattern from {@link #payload}, non-negative for unsigned/BOOL. */
    private static INDArray shifted(DataType type, int rows, int cols) {
        double[][] data = new double[rows][cols];
        for (int r = 0; r < rows; r++)
            for (int c = 0; c < cols; c++)
                data[r][c] = ((r * cols + c) * 5 + 1) % 7;
        return Nd4j.createFromArray(data).castTo(type);
    }

    private static boolean isUnsigned(DataType type) {
        return type == DataType.UBYTE || type == DataType.UINT16 || type == DataType.UINT32
                || type == DataType.UINT64;
    }

    private static void checkCount(String context, INDArray[] outputs, int expected, List<String> failures) {
        if (outputs.length != expected) {
            failures.add(context + ": " + outputs.length + " outputs, expected " + expected);
        }
    }

    private static void compare(String context, INDArray actual, INDArray expected, List<String> failures) {
        if (!header(context, actual, expected, failures)) return;
        double[] a = values(actual), e = values(expected);
        for (int i = 0; i < e.length; i++) {
            if (a[i] != e[i]) failures.add(context + ": element " + i + " = " + a[i] + ", expected " + e[i]);
        }
    }

    /** Same accumulation either way; the tolerance only absorbs float formatting of identical sums. */
    private static void compareClose(String context, INDArray actual, INDArray expected, List<String> failures) {
        if (!header(context, actual, expected, failures)) return;
        double[] a = values(actual), e = values(expected);
        for (int i = 0; i < e.length; i++) {
            if (Math.abs(a[i] - e[i]) > 1e-6 * Math.max(1, Math.abs(e[i]))) {
                failures.add(context + ": element " + i + " = " + a[i] + ", expected " + e[i]);
            }
        }
    }

    private static boolean header(String context, INDArray actual, INDArray expected, List<String> failures) {
        if (actual.dataType() != expected.dataType() || !Arrays.equals(actual.shape(), expected.shape())) {
            failures.add(context + ": got " + actual.dataType() + Arrays.toString(actual.shape()) + ", expected "
                    + expected.dataType() + Arrays.toString(expected.shape()));
            return false;
        }
        return true;
    }

    private static double[] values(INDArray array) {
        return array.castTo(DataType.DOUBLE).dup('c').data().asDouble();
    }

    private static void report(List<String> failures) {
        assertTrue(failures.isEmpty(), () -> failures.size() + " failures; first "
                + Math.min(MAX_REPORTED, failures.size()) + ":\n"
                + String.join("\n", failures.subList(0, Math.min(MAX_REPORTED, failures.size()))));
    }
}
