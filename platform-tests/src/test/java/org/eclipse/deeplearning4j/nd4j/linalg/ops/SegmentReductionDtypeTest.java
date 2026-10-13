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
import java.util.Arrays;
import java.util.List;
import java.util.Locale;
import java.util.Random;

import static org.junit.jupiter.api.Assertions.*;

/**
 * segment_{max,min,sum,prod} and unsorted_segment_{max,min,sum,prod} take every integer and floating type
 * (SD_NUMERIC_TYPES in the CPU and CUDA helpers). The CPU helpers fold each segment in T. On CUDA a vector input
 * folds in shared memory from the reduction's identity, and a matrix input folds its rows into the output with
 * sd::math::atomics: when every row lands in one segment, all rows race on the same addresses, and a 5-element row
 * puts neighbouring 8- and 16-bit elements in one 32-bit word.
 *
 * Results follow TensorFlow. An empty segment of a sorted op holds 0 for max, min and sum and 1 for prod. An empty
 * segment of an unsorted op holds numeric_limits&lt;T&gt;::lowest() for max (the most negative finite value, 0 for an
 * unsigned type), the largest finite value for min, 0 for sum and 1 for prod. A non-empty segment holds the fold of
 * its members, including members equal to the type's lowest or highest value or to an infinity. Every input is exact
 * in its type, and every partial sum or product stays exact, so results compare exactly.
 *
 * segment_mean, unsorted_segment_mean and unsorted_segment_sqrt_n fold in their floating output type, reading an input
 * of another type in the output type; an empty segment holds 0.
 *
 * The backprop ops send every input element the gradient of its segment's output. An element equal to its segment's
 * maximum (minimum) receives the segment gradient and every other element 0, so tied elements each receive it. Sum
 * passes the gradient, mean divides it by the member count and sqrt_n by the count's square root. Prod passes
 * g * prod / x, and, following TensorFlow, a segment holding one zero passes g * (the product of its other members)
 * to that zero and 0 to the rest, while a segment holding more zeros passes 0 to every member. gradOut, and the input
 * of every gradient but segment_max_bp and segment_min_bp, may hold another type than the output; the op reads them
 * in the output's type.
 *
 * Inputs and outputs may be column-major, a view stepping over every other row, or an offset view cut from the
 * interior of a larger array. Elements around a view hold a value that would change any result that read them, and
 * an output view's surroundings must keep their value.
 */
class SegmentReductionDtypeTest {
    private static final DataType[] TYPES = {DataType.BYTE, DataType.UBYTE, DataType.SHORT, DataType.UINT16,
            DataType.INT, DataType.UINT32, DataType.LONG, DataType.UINT64,
            DataType.HALF, DataType.BFLOAT16, DataType.FLOAT, DataType.DOUBLE};
    private static final DataType[] FLOAT_TYPES = {DataType.HALF, DataType.BFLOAT16, DataType.FLOAT,
            DataType.DOUBLE};
    private static final DataType[] INDEX_TYPES = {DataType.INT, DataType.LONG};
    /**
     * Input, output and value types of the mean and sqrt_n folds: each value type's summands are exact in the input
     * and output types, and so is every partial sum. unsorted_segment_sqrt_n takes no integer input.
     */
    private static final DataType[][] AVERAGE_TYPES = {
            {DataType.HALF, DataType.HALF, DataType.HALF},
            {DataType.BFLOAT16, DataType.BFLOAT16, DataType.BFLOAT16},
            {DataType.FLOAT, DataType.FLOAT, DataType.FLOAT},
            {DataType.DOUBLE, DataType.DOUBLE, DataType.DOUBLE},
            {DataType.HALF, DataType.DOUBLE, DataType.HALF},
            {DataType.BFLOAT16, DataType.FLOAT, DataType.BFLOAT16},
            {DataType.DOUBLE, DataType.HALF, DataType.HALF},
            {DataType.INT, DataType.FLOAT, DataType.FLOAT}};
    /**
     * Input, gradOut and output types of the mixed backprop cases. segment_max_bp and segment_min_bp outputs must
     * have their input's type; an integer input is only taken by the sum gradients.
     */
    private static final DataType[][] MIXED_BACKPROP_TYPES = {
            {DataType.FLOAT, DataType.DOUBLE, DataType.FLOAT},
            {DataType.HALF, DataType.FLOAT, DataType.HALF},
            {DataType.BFLOAT16, DataType.DOUBLE, DataType.BFLOAT16},
            {DataType.DOUBLE, DataType.HALF, DataType.DOUBLE},
            {DataType.HALF, DataType.DOUBLE, DataType.FLOAT},
            {DataType.DOUBLE, DataType.BFLOAT16, DataType.HALF},
            {DataType.FLOAT, DataType.HALF, DataType.DOUBLE},
            {DataType.INT, DataType.FLOAT, DataType.FLOAT}};
    private static final int ROWS = 48;
    private static final int COLUMNS = 5;
    /** Unsorted SPREAD ids skip 4 and stop at 5, so segments 4 and 6 are empty, one of them trailing. */
    private static final int[] SPREAD_IDS = {0, 1, 2, 3, 5};
    private static final int SPREAD_SEGMENTS = 7;
    /** Every CONTENDED row goes to segment 1; the unsorted op has a leading and a trailing empty segment. */
    private static final int CONTENDED_SEGMENTS = 3;
    private static final int MAX_REPORTED = 40;
    /** Held by the elements around an output view, which the op must leave alone. */
    private static final long OUTPUT_GAP = 77;
    /** Held by the elements around a gradOut view; any gradient that read one would change. */
    private static final long GRAD_GAP = 101;

    private enum Reduce { MAX, MIN, SUM, PROD }

    private enum Layout { SPREAD, CONTENDED }

    private enum Storage { C_ORDER, F_ORDER, STEPPED_VIEW, OFFSET_VIEW }

    private enum Average {
        SEGMENT_MEAN("segment_mean", true),
        UNSORTED_MEAN("unsorted_segment_mean", false),
        UNSORTED_SQRT_N("unsorted_segment_sqrt_n", false);

        final String op;
        final boolean sorted;

        Average(String op, boolean sorted) {
            this.op = op;
            this.sorted = sorted;
        }
    }

    private enum Grad { MAX, MIN, SUM, MEAN, PROD, SQRT_N }

    @Test
    void foldsEverySegmentExactlyForEveryTypeAndLayout() {
        List<String> failures = new ArrayList<>();
        int cases = 0;
        for (DataType type : TYPES) {
            Kind kind = new Kind(type);
            for (Reduce reduce : Reduce.values()) {
                for (boolean sorted : new boolean[]{true, false}) {
                    for (Layout layout : Layout.values()) {
                        for (int rank = 1; rank <= 2; rank++) {
                            for (DataType indexType : INDEX_TYPES) {
                                long seed = ((((type.ordinal() * 4L + reduce.ordinal()) * 2 + (sorted ? 1 : 0)) * 2
                                        + layout.ordinal()) * 2 + rank) * 2 + (indexType == DataType.INT ? 0 : 1);
                                int[] ids = segmentIds(layout, sorted, new Random(seed));
                                int segments = sorted ? ids[ids.length - 1] + 1
                                        : layout == Layout.SPREAD ? SPREAD_SEGMENTS : CONTENDED_SEGMENTS;
                                int columns = rank == 1 ? 1 : COLUMNS;
                                Values data = generate(kind, reduce, ids, columns, new Random(seed * 31 + 7));
                                String context = type + " " + (sorted ? "segment_" : "unsorted_segment_")
                                        + reduce.name().toLowerCase(Locale.ROOT) + " " + layout + " rank " + rank
                                        + " " + indexType + " indices";
                                runCase(context, kind, reduce, sorted, rank, indexType, ids, segments, data,
                                        Storage.C_ORDER, Storage.C_ORDER, failures);
                                cases++;
                            }
                        }
                    }
                }
            }
        }
        report(failures, cases);
    }

    /**
     * Max over members that all equal the type's lowest value (0 unsigned, -128 for BYTE, -inf floating) and min over
     * members that all equal its highest value (+inf floating) must return that value, not the reduction's starting
     * value or the empty-segment value.
     */
    @Test
    void segmentsHoldingTheTypeExtremesKeepThem() {
        int[] ids = {0, 0, 0, 2, 2};
        List<String> failures = new ArrayList<>();
        int cases = 0;
        for (DataType type : TYPES) {
            Kind kind = new Kind(type);
            for (Reduce reduce : new Reduce[]{Reduce.MAX, Reduce.MIN}) {
                for (boolean sorted : new boolean[]{true, false}) {
                    for (int rank = 1; rank <= 2; rank++) {
                        int columns = rank == 1 ? 1 : COLUMNS;
                        Values data = new Values(kind, ids.length, columns);
                        for (int r = 0; r < ids.length; r++) {
                            for (int c = 0; c < columns; c++) {
                                if (kind.floating) {
                                    data.floats[r][c] = reduce == Reduce.MAX ? Double.NEGATIVE_INFINITY
                                            : Double.POSITIVE_INFINITY;
                                } else {
                                    data.ints[r][c] = reduce == Reduce.MAX ? kind.lowestInt() : kind.highestInt();
                                }
                            }
                        }
                        int segments = sorted ? 3 : 4;
                        String context = type + " " + (sorted ? "segment_" : "unsorted_segment_")
                                + reduce.name().toLowerCase(Locale.ROOT) + " of " + (reduce == Reduce.MAX
                                ? "lowest" : "highest") + " values, rank " + rank;
                        runCase(context, kind, reduce, sorted, rank, DataType.INT, ids, segments, data,
                                Storage.C_ORDER, Storage.C_ORDER, failures);
                        cases++;
                    }
                }
            }
        }
        report(failures, cases);
    }

    /** Every storage pairing of input and output other than both row-major, for every type and reduction. */
    @Test
    void foldsColumnMajorAndViewOperands() {
        List<String> failures = new ArrayList<>();
        int cases = 0;
        for (DataType type : TYPES) {
            Kind kind = new Kind(type);
            for (Reduce reduce : Reduce.values()) {
                for (boolean sorted : new boolean[]{true, false}) {
                    for (int rank = 1; rank <= 2; rank++) {
                        for (Storage inStorage : Storage.values()) {
                            for (Storage outStorage : Storage.values()) {
                                if (inStorage == Storage.C_ORDER && outStorage == Storage.C_ORDER) continue;
                                long seed = ((((type.ordinal() * 4L + reduce.ordinal()) * 2 + (sorted ? 1 : 0)) * 2
                                        + rank) * 4 + inStorage.ordinal()) * 4 + outStorage.ordinal() + 100_003;
                                int[] ids = segmentIds(Layout.SPREAD, sorted, new Random(seed));
                                int segments = sorted ? ids[ids.length - 1] + 1 : SPREAD_SEGMENTS;
                                int columns = rank == 1 ? 1 : COLUMNS;
                                Values data = generate(kind, reduce, ids, columns, new Random(seed * 31 + 7));
                                String context = type + " " + (sorted ? "segment_" : "unsorted_segment_")
                                        + reduce.name().toLowerCase(Locale.ROOT) + " rank " + rank + " input "
                                        + inStorage + " output " + outStorage;
                                runCase(context, kind, reduce, sorted, rank, DataType.INT, ids, segments, data,
                                        inStorage, outStorage, failures);
                                cases++;
                            }
                        }
                    }
                }
            }
        }
        report(failures, cases);
    }

    /**
     * Mean and sqrt_n of exact summands: the sum is exact, so mean is within one unit in the last place of the output
     * type and sqrt_n, which also rounds the square root, within two.
     */
    @Test
    void meanAndSqrtNFoldInTheOutputType() {
        List<String> failures = new ArrayList<>();
        int cases = 0;
        for (DataType[] types : AVERAGE_TYPES) {
            Kind in = new Kind(types[0]);
            Kind out = new Kind(types[1]);
            Kind valueKind = new Kind(types[2]);
            for (Average average : Average.values()) {
                if (average == Average.UNSORTED_SQRT_N && !in.floating) continue;
                for (int rank = 1; rank <= 2; rank++) {
                    for (Storage[] storage : storageTriples()) {
                        String context = average.op + " input " + in.type + " " + storage[0] + ", output "
                                + out.type + " " + storage[2] + ", rank " + rank;
                        Random random = new Random(context.hashCode());
                        int[] ids = segmentIds(Layout.SPREAD, average.sorted, random);
                        int segments = average.sorted ? ids[ids.length - 1] + 1 : SPREAD_SEGMENTS;
                        int columns = rank == 1 ? 1 : COLUMNS;
                        Values data = generate(valueKind, Reduce.SUM, ids, columns, random).in(in);
                        runAverage(context, average, in, data, out, rank, ids, segments, storage, failures);
                        cases++;
                    }
                }
            }
        }
        report(failures, cases);
    }

    /** Every backprop op for every floating type, with every operand in every storage. */
    @Test
    void backpropSendsEveryMemberItsGradient() {
        List<String> failures = new ArrayList<>();
        int cases = 0;
        for (DataType type : FLOAT_TYPES) {
            for (Grad grad : Grad.values()) {
                for (boolean sorted : new boolean[]{true, false}) {
                    if (sorted && grad == Grad.SQRT_N) continue;
                    for (int rank = 1; rank <= 2; rank++) {
                        for (Storage[] storage : storageTriples()) {
                            runBackprop(grad, sorted, rank, type, type, type, storage, failures);
                            cases++;
                        }
                    }
                }
            }
        }
        report(failures, cases);
    }

    /** gradOut, and an unsorted op's input, of another type than the output. */
    @Test
    void backpropReadsOperandsOfAnotherTypeInTheOutputType() {
        List<String> failures = new ArrayList<>();
        int cases = 0;
        for (DataType[] types : MIXED_BACKPROP_TYPES) {
            for (Grad grad : Grad.values()) {
                if (!types[0].isFPType() && grad != Grad.SUM) continue;
                for (boolean sorted : new boolean[]{true, false}) {
                    if (sorted && (grad == Grad.SQRT_N
                            || ((grad == Grad.MAX || grad == Grad.MIN) && types[0] != types[2]))) continue;
                    for (int rank = 1; rank <= 2; rank++) {
                        for (Storage[] storage : storageTriples()) {
                            runBackprop(grad, sorted, rank, types[0], types[1], types[2], storage, failures);
                            cases++;
                        }
                    }
                }
            }
        }
        report(failures, cases);
    }

    /**
     * Max and min backprop over integer operands match members by exact equality, including members equal to the
     * type's lowest or highest value.
     */
    @Test
    void integerExtremumBackpropMatchesExactly() {
        List<String> failures = new ArrayList<>();
        int cases = 0;
        for (DataType type : TYPES) {
            if (type.isFPType()) continue;
            for (Grad grad : new Grad[]{Grad.MAX, Grad.MIN}) {
                for (boolean sorted : new boolean[]{true, false}) {
                    for (int rank = 1; rank <= 2; rank++) {
                        for (Storage[] storage : storageTriples()) {
                            runBackprop(grad, sorted, rank, type, type, type, storage, failures);
                            cases++;
                        }
                    }
                }
            }
        }
        report(failures, cases);
    }

    /**
     * Prod backprop for segments holding no zero, one zero, two zeros, a lone zero and a lone non-zero member. Column
     * 1 negates every member, so its zeros are -0.0, which count as zeros.
     */
    @Test
    void prodBackpropFollowsTensorFlowForZeroMembers() {
        int[] ids = {0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 4};
        double[] x = {2, 3, 4, 5, 0, 7, 0, 1, 0, 0, 3};
        double[] g = {1, 2, 3, 4, 5, 6};
        double[] expected = {12, 8, 6, 0, 70, 0, 0, 0, 0, 4, 5};
        List<String> failures = new ArrayList<>();
        int cases = 0;
        for (DataType type : FLOAT_TYPES) {
            Kind kind = new Kind(type);
            for (boolean sorted : new boolean[]{true, false}) {
                // The unsorted op gets a trailing empty segment, whose gradient no member receives.
                int segments = sorted ? 5 : 6;
                for (int rank = 1; rank <= 2; rank++) {
                    int columns = rank == 1 ? 1 : 2;
                    Values xs = new Values(kind, ids.length, columns);
                    Values gs = new Values(kind, segments, columns);
                    for (int c = 0; c < columns; c++) {
                        for (int r = 0; r < ids.length; r++) xs.floats[r][c] = c == 0 ? x[r] : -x[r];
                        for (int s = 0; s < segments; s++) gs.floats[s][c] = g[s];
                        for (int r = 0; r < ids.length; r++) {
                            assertEquals(expected[r], floatGradient(Grad.PROD, xs, g[ids[r]], members(ids, ids[r]),
                                    r, c), "oracle, row " + r + " column " + c);
                        }
                    }
                    for (Storage[] storage : storageTriples()) {
                        String context = backpropOp(Grad.PROD, sorted) + " of zero members, " + type + " input "
                                + storage[0] + ", gradOut " + storage[1] + ", output " + storage[2] + ", rank "
                                + rank;
                        runBackprop(context, Grad.PROD, sorted, rank, ids, segments, kind, xs, kind, gs, kind,
                                storage, failures);
                        cases++;
                    }
                }
            }
        }
        report(failures, cases);
    }

    private static void runCase(String context, Kind kind, Reduce reduce, boolean sorted, int rank,
                                DataType indexType, int[] ids, int segments, Values data, Storage inStorage,
                                Storage outStorage, List<String> failures) {
        int columns = data.columns;
        INDArray input = place(kind, data, rank, inStorage, inputGapInt(kind, reduce), inputGapFloat(kind, reduce),
                "input", context, failures);
        if (input == null) return;
        long[] outputShape = rank == 1 ? new long[]{segments} : new long[]{segments, columns};
        INDArray[] backing = new INDArray[1];
        INDArray output = outputArray(kind, outputShape, outStorage, backing, context, failures);
        if (output == null) return;

        DynamicCustomOp.DynamicCustomOpsBuilder builder = DynamicCustomOp.builder(
                (sorted ? "segment_" : "unsorted_segment_") + reduce.name().toLowerCase(Locale.ROOT))
                .addInputs(input, indices(ids, indexType)).addOutputs(output);
        if (!sorted) builder.addIntegerArguments(segments);
        if (!exec(builder.build(), context, failures)) return;

        for (int s = 0; s < segments; s++) {
            List<Integer> members = members(ids, s);
            for (int c = 0; c < columns; c++) {
                String expected = kind.fold(reduce, sorted, data, members, c);
                String actual = kind.describe(output, rank, s, c);
                if (!actual.equals(expected)) {
                    failures.add(context + ": segment " + s + " column " + c + " (" + members.size()
                            + " members) = " + actual + ", expected " + expected);
                }
            }
        }
        checkBacking(kind, backing[0], output, outStorage, rank, context, failures);
    }

    private static void runAverage(String context, Average average, Kind in, Values data, Kind out, int rank,
                                   int[] ids, int segments, Storage[] storage, List<String> failures) {
        int columns = data.columns;
        INDArray input = place(in, data, rank, storage[0], inputGapInt(in, Reduce.SUM),
                inputGapFloat(in, Reduce.SUM), "input", context, failures);
        if (input == null) return;
        long[] outputShape = rank == 1 ? new long[]{segments} : new long[]{segments, columns};
        INDArray[] backing = new INDArray[1];
        INDArray output = outputArray(out, outputShape, storage[2], backing, context, failures);
        if (output == null) return;

        DynamicCustomOp.DynamicCustomOpsBuilder builder = DynamicCustomOp.builder(average.op)
                .addInputs(input, indices(ids, DataType.INT)).addOutputs(output);
        if (!average.sorted) builder.addIntegerArguments(segments);
        if (!exec(builder.build(), context, failures)) return;

        for (int s = 0; s < segments; s++) {
            List<Integer> members = members(ids, s);
            for (int c = 0; c < columns; c++) {
                double sum = 0;
                for (int member : members) sum += data.value(member, c);
                double exact = members.isEmpty() ? 0.0 : average == Average.UNSORTED_SQRT_N
                        ? sum / Math.sqrt(members.size()) : sum / members.size();
                double actual = rank == 1 ? output.getDouble(s) : output.getDouble(s, c);
                double tolerance = (average == Average.UNSORTED_SQRT_N ? 2 : 1) * out.ulp(exact);
                if (!(Math.abs(actual - exact) <= tolerance)) {
                    failures.add(context + ": segment " + s + " column " + c + " (" + members.size()
                            + " members, sum " + sum + ") = " + actual + ", expected " + exact + " within "
                            + tolerance);
                }
            }
        }
        checkBacking(out, backing[0], output, storage[2], rank, context, failures);
    }

    private static void runBackprop(Grad grad, boolean sorted, int rank, DataType inType, DataType gradType,
                                    DataType outType, Storage[] storage, List<String> failures) {
        String context = backpropOp(grad, sorted) + " input " + inType + " " + storage[0] + ", gradOut " + gradType
                + " " + storage[1] + ", output " + outType + " " + storage[2] + ", rank " + rank;
        Random random = new Random(context.hashCode());
        int[] ids = segmentIds(Layout.SPREAD, sorted, random);
        int segments = sorted ? ids[ids.length - 1] + 1 : SPREAD_SEGMENTS;
        int columns = rank == 1 ? 1 : COLUMNS;
        int[] counts = new int[segments];
        for (int id : ids) counts[id]++;
        Kind in = new Kind(inType);
        Kind gradKind = new Kind(gradType);
        Values x = backpropInputs(in, grad, ids, segments, columns, random);
        Values g = backpropGradients(gradKind, grad, counts, columns, random);
        runBackprop(context, grad, sorted, rank, ids, segments, in, x, gradKind, g, new Kind(outType), storage,
                failures);
    }

    private static void runBackprop(String context, Grad grad, boolean sorted, int rank, int[] ids, int segments,
                                    Kind in, Values x, Kind gradKind, Values g, Kind out, Storage[] storage,
                                    List<String> failures) {
        int columns = x.columns;
        Reduce gapReduce = grad == Grad.MAX ? Reduce.MAX : grad == Grad.MIN ? Reduce.MIN
                : grad == Grad.PROD ? Reduce.PROD : Reduce.SUM;
        INDArray input = place(in, x, rank, storage[0], inputGapInt(in, gapReduce), inputGapFloat(in, gapReduce),
                "input", context, failures);
        if (input == null) return;
        INDArray gradOut = place(gradKind, g, rank, storage[1], GRAD_GAP, GRAD_GAP, "gradOut", context, failures);
        if (gradOut == null) return;
        INDArray[] backing = new INDArray[1];
        INDArray output = outputArray(out, input.shape(), storage[2], backing, context, failures);
        if (output == null) return;

        DynamicCustomOp.DynamicCustomOpsBuilder builder = DynamicCustomOp.builder(backpropOp(grad, sorted))
                .addInputs(input, indices(ids, DataType.INT), gradOut)
                .addOutputs(output, Nd4j.create(DataType.INT, ids.length));
        if (!sorted) builder.addIntegerArguments(segments);
        if (!exec(builder.build(), context, failures)) return;

        for (int s = 0; s < segments; s++) {
            List<Integer> members = members(ids, s);
            for (int c = 0; c < columns; c++) {
                for (int r : members) {
                    String place = context + ": row " + r + " column " + c + " (segment " + s + ", "
                            + members.size() + " members)";
                    if (grad == Grad.SQRT_N) {
                        double exact = g.value(s, c) / Math.sqrt(members.size());
                        double actual = rank == 1 ? output.getDouble(r) : output.getDouble(r, c);
                        if (!(Math.abs(actual - exact) <= 2 * out.ulp(exact))) {
                            failures.add(place + " = " + actual + ", expected " + exact + " within "
                                    + 2 * out.ulp(exact));
                        }
                        continue;
                    }
                    String expected = out.floating
                            ? out.describe(floatGradient(grad, x, g.value(s, c), members, r, c))
                            : out.describe(integerGradient(grad, out, x, g.ints[s][c], members, r, c));
                    String actual = out.describe(output, rank, r, c);
                    if (!actual.equals(expected)) failures.add(place + " = " + actual + ", expected " + expected);
                }
            }
        }
        checkBacking(out, backing[0], output, storage[2], rank, context, failures);
    }

    private static String backpropOp(Grad grad, boolean sorted) {
        return (sorted ? "segment_" : "unsorted_segment_") + grad.name().toLowerCase(Locale.ROOT) + "_bp";
    }

    /** The gradient input row {@code row} receives, for every gradient but SQRT_N, which is not exact. */
    private static double floatGradient(Grad grad, Values x, double g, List<Integer> members, int row, int c) {
        switch (grad) {
            case MAX:
            case MIN: {
                double extremum = x.value(members.get(0), c);
                for (int member : members) {
                    double v = x.value(member, c);
                    if (grad == Grad.MAX ? v > extremum : v < extremum) extremum = v;
                }
                return x.value(row, c) == extremum ? g : 0.0;
            }
            case SUM:
                return g;
            case MEAN:
                return g / members.size();
            case PROD: {
                int zeros = 0;
                double nonZeroProd = 1;
                for (int member : members) {
                    double v = x.value(member, c);
                    if (v == 0) zeros++;
                    else nonZeroProd *= v;
                }
                double v = x.value(row, c);
                if (zeros == 0) return g * (nonZeroProd / v);
                return zeros == 1 && v == 0 ? g * nonZeroProd : 0.0;
            }
            default:
                throw new IllegalArgumentException("No exact gradient for " + grad);
        }
    }

    private static long integerGradient(Grad grad, Kind kind, Values x, long g, List<Integer> members, int row,
                                        int c) {
        if (grad != Grad.MAX && grad != Grad.MIN) throw new IllegalArgumentException("No integer " + grad);
        long extremum = x.ints[members.get(0)][c];
        for (int member : members) {
            long v = x.ints[member][c];
            int order = kind.compare(v, extremum);
            if (grad == Grad.MAX ? order > 0 : order < 0) extremum = v;
        }
        return x.ints[row][c] == extremum ? g : 0;
    }

    /**
     * Backprop inputs. Max/min members are small multiples of 1 or, in even columns, of 2^-24, so segments hold ties
     * and neighbours closer together than any tolerance would separate; integer members are sometimes the type's
     * lowest or highest value. Prod members are 0, +-1 or +-2, with at most ten twos per segment, so every product and
     * quotient is exact. The other gradients do not read the input.
     */
    private static Values backpropInputs(Kind kind, Grad grad, int[] ids, int segments, int columns,
                                         Random random) {
        Values x = new Values(kind, ids.length, columns);
        int[][] twos = new int[segments][columns];
        for (int r = 0; r < ids.length; r++) {
            for (int c = 0; c < columns; c++) {
                long k;
                if (grad == Grad.MAX || grad == Grad.MIN) {
                    if (kind.floating) {
                        x.floats[r][c] = (random.nextInt(31) - 15) * (c % 2 == 0 ? Math.scalb(1.0, -24) : 1.0);
                        continue;
                    }
                    if (random.nextInt(8) == 0) k = random.nextBoolean() ? kind.lowestInt() : kind.highestInt();
                    else k = kind.unsigned ? random.nextInt(31) : random.nextInt(31) - 15;
                } else if (grad == Grad.PROD) {
                    double u = random.nextDouble();
                    if (u < 0.1) {
                        k = 0;
                    } else if (u < 0.4 && twos[ids[r]][c] < 10) {
                        k = 2;
                        twos[ids[r]][c]++;
                    } else {
                        k = 1;
                    }
                    if (!kind.unsigned && random.nextBoolean()) k = -k;
                } else {
                    k = kind.unsigned ? random.nextInt(31) : random.nextInt(31) - 15;
                }
                if (kind.floating) x.floats[r][c] = k;
                else x.ints[r][c] = k;
            }
        }
        return x;
    }

    /**
     * gradOut for {@code counts.length} segments: non-zero integers up to 12 in magnitude, and for mean the member
     * count times a power of two, so every gradient is exact in any floating type.
     */
    private static Values backpropGradients(Kind kind, Grad grad, int[] counts, int columns, Random random) {
        Values g = new Values(kind, counts.length, columns);
        for (int s = 0; s < counts.length; s++) {
            for (int c = 0; c < columns; c++) {
                long value = grad == Grad.MEAN ? (long) Math.max(counts[s], 1) << random.nextInt(4)
                        : 1 + random.nextInt(12);
                if (!kind.unsigned && random.nextBoolean()) value = -value;
                if (kind.floating) g.floats[s][c] = value;
                else g.ints[s][c] = value;
            }
        }
        return g;
    }

    /** Input, gradOut and output storage: each storage for all three, then each rotated across the three. */
    private static Storage[][] storageTriples() {
        Storage[] all = Storage.values();
        List<Storage[]> triples = new ArrayList<>();
        for (int i = 0; i < all.length; i++) {
            triples.add(new Storage[]{all[i], all[i], all[i]});
            triples.add(new Storage[]{all[i], all[(i + 1) % all.length], all[(i + 2) % all.length]});
        }
        return triples.toArray(new Storage[0][]);
    }

    private static List<Integer> members(int[] ids, int segment) {
        List<Integer> members = new ArrayList<>();
        for (int r = 0; r < ids.length; r++) {
            if (ids[r] == segment) members.add(r);
        }
        return members;
    }

    private static INDArray indices(int[] ids, DataType indexType) {
        if (indexType == DataType.INT) return Nd4j.createFromArray(ids.clone());
        long[] wide = new long[ids.length];
        for (int r = 0; r < ids.length; r++) wide[r] = ids[r];
        return Nd4j.createFromArray(wide);
    }

    /** Runs {@code op}; returns false after recording a failure when it throws. */
    private static boolean exec(DynamicCustomOp op, String context, List<String> failures) {
        try {
            Nd4j.getExecutioner().exec(op);
            return true;
        } catch (RuntimeException e) {
            failures.add(context + ": threw " + e);
            return false;
        }
    }

    /**
     * {@code data} in an array of {@code kind}'s type stored as {@code storage}; around a view, the backing array holds
     * the gap value. Returns null after recording a failure when the array does not hold {@code data}.
     */
    private static INDArray place(Kind kind, Values data, int rank, Storage storage, long gapInt, double gapFloat,
                                  String role, String context, List<String> failures) {
        INDArray dense = kind.array(data, rank);
        INDArray placed;
        switch (storage) {
            case C_ORDER:
                placed = dense;
                break;
            case F_ORDER:
                placed = dense.dup('f');
                break;
            default:
                placed = cut(kind.filled(backingShape(storage, dense.shape()), gapInt, gapFloat), storage,
                        dense.shape(), context, failures);
                if (placed == null) return null;
                placed.assign(dense);
                break;
        }
        int rows = (int) dense.size(0);
        for (int r = 0; r < rows; r++) {
            for (int c = 0; c < data.columns; c++) {
                String stored = kind.describe(placed, rank, r, c);
                String wanted = kind.describe(data, r, c);
                if (!stored.equals(wanted)) {
                    failures.add(context + ": " + role + "[" + r + "," + c + "] stored as " + stored + ", wanted "
                            + wanted);
                    return null;
                }
            }
        }
        return placed;
    }

    /**
     * An output of {@code shape} stored as {@code storage}. A view is cut from a backing array filled with OUTPUT_GAP,
     * returned in {@code backing[0]}.
     */
    private static INDArray outputArray(Kind kind, long[] shape, Storage storage, INDArray[] backing,
                                        String context, List<String> failures) {
        switch (storage) {
            case C_ORDER:
                return Nd4j.create(kind.type, shape, 'c');
            case F_ORDER:
                return Nd4j.create(kind.type, shape, 'f');
            default:
                backing[0] = kind.filled(backingShape(storage, shape), OUTPUT_GAP, OUTPUT_GAP);
                return cut(backing[0], storage, shape, context, failures);
        }
    }

    /** Every element of {@code backing} outside the output view must still hold OUTPUT_GAP. */
    private static void checkBacking(Kind kind, INDArray backing, INDArray output, Storage storage, int rank,
                                     String context, List<String> failures) {
        if (backing == null) return;
        // Rebuild the backing array the op should have left: the gap value everywhere, the result in the view.
        INDArray expectedBacking = kind.filled(backing.shape(), OUTPUT_GAP, OUTPUT_GAP);
        INDArray expectedView = cut(expectedBacking, storage, output.shape(), context, failures);
        if (expectedView == null) return;
        expectedView.assign(output);
        long backingRows = backing.size(0);
        long backingColumns = rank == 1 ? 1 : backing.size(1);
        for (int r = 0; r < backingRows; r++) {
            for (int c = 0; c < backingColumns; c++) {
                String actual = kind.describe(backing, rank, r, c);
                String expected = kind.describe(expectedBacking, rank, r, c);
                if (!actual.equals(expected)) {
                    failures.add(context + ": output backing [" + r + "," + c + "] = " + actual + ", expected "
                            + expected + " (written outside the output view)");
                }
            }
        }
    }

    /** Value around an input view: one that would change the fold of any segment that read it. */
    private static long inputGapInt(Kind kind, Reduce reduce) {
        switch (reduce) {
            case MAX: return kind.highestInt();
            case MIN: return kind.lowestInt();
            case SUM: return 3;
            default: return 0;
        }
    }

    private static double inputGapFloat(Kind kind, Reduce reduce) {
        switch (reduce) {
            case MAX: return kind.floating ? kind.highestFloat() : 0;
            case MIN: return kind.floating ? -kind.highestFloat() : 0;
            case SUM: return 3;
            default: return 0;
        }
    }

    /** Shape of the array a STEPPED_VIEW or OFFSET_VIEW of {@code shape} is cut from. */
    private static long[] backingShape(Storage storage, long[] shape) {
        long[] backing = shape.clone();
        if (storage == Storage.STEPPED_VIEW) {
            backing[0] = 2 * shape[0];
        } else {
            backing[0] = shape[0] + (shape.length == 1 ? 3 : 1);
            if (shape.length == 2) backing[1] = shape[1] + 2;
        }
        return backing;
    }

    /**
     * STEPPED_VIEW takes every other row of {@code backing}; OFFSET_VIEW takes an interior block that starts past its
     * first elements. Returns null after recording a failure when the result is not a view of {@code shape}.
     */
    private static INDArray cut(INDArray backing, Storage storage, long[] shape, String context,
                                List<String> failures) {
        INDArray view;
        if (storage == Storage.STEPPED_VIEW) {
            INDArrayIndex rows = NDArrayIndex.interval(0, 2, 2 * shape[0]);
            view = shape.length == 1 ? backing.get(rows) : backing.get(rows, NDArrayIndex.all());
        } else if (shape.length == 1) {
            view = backing.get(NDArrayIndex.interval(3, 3 + shape[0]));
        } else {
            view = backing.get(NDArrayIndex.interval(1, 1 + shape[0]), NDArrayIndex.interval(1, 1 + shape[1]));
        }
        if (!view.isView() || !Arrays.equals(view.shape(), shape)) {
            failures.add(context + ": " + storage + " of " + Arrays.toString(backing.shape()) + " gave "
                    + (view.isView() ? "a view" : "a copy") + " of shape " + Arrays.toString(view.shape())
                    + ", wanted a view of " + Arrays.toString(shape));
            return null;
        }
        return view;
    }

    /** Sorted ids are the unsorted ids in ascending order, so both forms see the same multiset of segments. */
    private static int[] segmentIds(Layout layout, boolean sorted, Random random) {
        int[] ids = new int[ROWS];
        for (int r = 0; r < ROWS; r++) {
            ids[r] = layout == Layout.CONTENDED ? 1 : SPREAD_IDS[random.nextInt(SPREAD_IDS.length)];
        }
        if (sorted) Arrays.sort(ids);
        return ids;
    }

    private static Values generate(Kind kind, Reduce reduce, int[] ids, int columns, Random random) {
        Values data = new Values(kind, ids.length, columns);
        int maxSegment = 0;
        for (int id : ids) maxSegment = Math.max(maxSegment, id);
        for (int c = 0; c < columns; c++) {
            int[] members = new int[maxSegment + 1];
            int[] twos = new int[maxSegment + 1];
            for (int r = 0; r < ids.length; r++) {
                int s = ids[r];
                boolean first = members[s]++ == 0;
                switch (reduce) {
                    case MAX:
                    case MIN:
                        kind.setOrdered(data, r, c, random);
                        break;
                    case SUM:
                        kind.setSummand(data, r, c, first, random);
                        break;
                    case PROD:
                        twos[s] += kind.setFactor(data, r, c, first, twos[s], random);
                        break;
                    default:
                        throw new IllegalArgumentException("Unknown reduction " + reduce);
                }
            }
        }
        return data;
    }

    private static void report(List<String> failures, int cases) {
        assertTrue(failures.isEmpty(), () -> failures.size() + " failures across " + cases + " cases; first "
                + Math.min(MAX_REPORTED, failures.size()) + ":\n"
                + String.join("\n", failures.subList(0, Math.min(MAX_REPORTED, failures.size()))));
    }

    /** Row-major values of one case: integer types hold their bits in a long (UINT64 as two's complement). */
    private static final class Values {
        final int columns;
        final long[][] ints;
        final double[][] floats;

        Values(Kind kind, int rows, int columns) {
            this.columns = columns;
            this.ints = kind.floating ? null : new long[rows][columns];
            this.floats = kind.floating ? new double[rows][columns] : null;
        }

        double value(int r, int c) {
            return floats != null ? floats[r][c] : ints[r][c];
        }

        /** These values held by {@code kind}'s representation; every value must be exact in that type. */
        Values in(Kind kind) {
            int rows = floats != null ? floats.length : ints.length;
            Values converted = new Values(kind, rows, columns);
            for (int r = 0; r < rows; r++) {
                for (int c = 0; c < columns; c++) {
                    if (kind.floating) converted.floats[r][c] = value(r, c);
                    else if (ints != null) converted.ints[r][c] = ints[r][c];
                    else converted.ints[r][c] = (long) floats[r][c];
                }
            }
            return converted;
        }
    }

    private static final class Kind {
        final DataType type;
        final boolean floating;
        final boolean unsigned;
        final int bits;

        Kind(DataType type) {
            this.type = type;
            this.floating = type.isFPType();
            this.unsigned = type.isIntType() && !type.isSigned();
            this.bits = type.width() * 8;
        }

        long lowestInt() {
            if (unsigned) return 0;
            return bits == 64 ? Long.MIN_VALUE : -(1L << (bits - 1));
        }

        long highestInt() {
            if (unsigned) return bits == 64 ? -1L : (1L << bits) - 1;
            return bits == 64 ? Long.MAX_VALUE : (1L << (bits - 1)) - 1;
        }

        double highestFloat() {
            switch (type) {
                case HALF: return 65504.0;
                case BFLOAT16: return Float.intBitsToFloat(0x7F7F0000);
                case FLOAT: return Float.MAX_VALUE;
                case DOUBLE: return Double.MAX_VALUE;
                default: throw new IllegalStateException(type + " is not floating");
            }
        }

        /** Spacing of the type's values at {@code value}'s magnitude. */
        double ulp(double value) {
            int precision;
            int minExponent;
            switch (type) {
                case HALF: precision = 11; minExponent = -14; break;
                case BFLOAT16: precision = 8; minExponent = -126; break;
                case FLOAT: precision = 24; minExponent = -126; break;
                case DOUBLE: precision = 53; minExponent = -1022; break;
                default: throw new IllegalStateException(type + " is not floating");
            }
            int exponent = value == 0 ? minExponent : Math.max(Math.getExponent(value), minExponent);
            return Math.scalb(1.0, exponent - (precision - 1));
        }

        int compare(long a, long b) {
            return unsigned && bits == 64 ? Long.compareUnsigned(a, b) : Long.compare(a, b);
        }

        /** Max/min members: mostly uniform over the type's values, sometimes a boundary value. */
        void setOrdered(Values data, int r, int c, Random random) {
            boolean boundary = random.nextInt(6) == 0;
            if (floating) {
                double value;
                if (boundary) {
                    double[] pool = {-highestFloat(), highestFloat(), 0.0, 1.0, -1.0};
                    value = pool[random.nextInt(pool.length)];
                } else {
                    // k * 2^e with k inside the significand: exact in the type.
                    long k;
                    int e;
                    switch (type) {
                        case HALF: k = random.nextInt(4095) - 2047; e = random.nextInt(9) - 4; break;
                        case BFLOAT16: k = random.nextInt(511) - 255; e = random.nextInt(81) - 40; break;
                        case FLOAT: k = random.nextInt((1 << 25) - 1) - ((1 << 24) - 1); e = random.nextInt(121) - 60; break;
                        default: k = random.nextLong() >> 11; e = random.nextInt(401) - 200; break;
                    }
                    value = Math.scalb((double) k, e);
                }
                data.floats[r][c] = value;
            } else {
                long value;
                if (boundary) {
                    long[] pool = {lowestInt(), lowestInt() + 1, highestInt() - 1, highestInt(), 0, 1};
                    value = pool[random.nextInt(pool.length)];
                } else if (bits == 64) {
                    value = random.nextLong();
                } else {
                    long range = highestInt() - lowestInt() + 1;
                    value = lowestInt() + Math.floorMod(random.nextLong(), range);
                }
                data.ints[r][c] = value;
            }
        }

        /**
         * One large first member per segment and small others. The large value sets the high bits (the top bit for
         * unsigned types); with 48 members the sum of magnitudes stays inside the type and, for floating types,
         * inside its exact-integer range, so every partial sum is exact in any order.
         */
        void setSummand(Values data, int r, int c, boolean first, Random random) {
            long big;
            long small;
            switch (type) {
                case BYTE: big = 32; small = 1; break;
                case UBYTE: big = 128; small = 2; break;
                case SHORT: big = 8192; small = 100; break;
                case UINT16: big = 32768; small = 500; break;
                case INT: big = 1L << 30; small = 1_000_000; break;
                case UINT32: big = (1L << 31) + 7; small = 1_000_000; break;
                case LONG: big = (1L << 62) + 3; small = 1_000_000_000L; break;
                case UINT64: big = Long.MIN_VALUE + 3; small = 1_000_000_000L; break;
                case HALF: big = 1024; small = 2; break;
                case BFLOAT16: big = 128; small = 1; break;
                case FLOAT: big = 1L << 23; small = 1000; break;
                case DOUBLE: big = 1L << 52; small = 1_000_000; break;
                default: throw new IllegalStateException("No summands for " + type);
            }
            long value;
            if (first) {
                value = !unsigned && random.nextBoolean() ? -big : big;
            } else {
                value = unsigned ? random.nextInt((int) Math.min(small, Integer.MAX_VALUE - 1) + 1)
                        : random.nextInt((int) (2 * small + 1)) - small;
            }
            if (floating) data.floats[r][c] = value;
            else data.ints[r][c] = value;
        }

        /**
         * Products of +-2^k: a first member 2^seedBits sets the high bits, then 1, 2 or -1. Every partial product has
         * a magnitude no larger than the final one and stays inside the type, so any order is exact.
         * Returns 1 when the member is a factor of two.
         */
        int setFactor(Values data, int r, int c, boolean first, int twosSoFar, Random random) {
            int maxTwos;
            int seedBits;
            switch (type) {
                case BYTE: maxTwos = 6; seedBits = 0; break;
                case UBYTE: maxTwos = 7; seedBits = 0; break;
                case SHORT: maxTwos = 14; seedBits = 4; break;
                case UINT16: maxTwos = 15; seedBits = 4; break;
                case INT: maxTwos = 30; seedBits = 12; break;
                case UINT32: maxTwos = 31; seedBits = 14; break;
                case LONG: maxTwos = 62; seedBits = 40; break;
                case UINT64: maxTwos = 63; seedBits = 44; break;
                case HALF: maxTwos = 15; seedBits = 4; break;
                default: maxTwos = 60; seedBits = 30; break;
            }
            long value;
            int two = 0;
            if (first) {
                value = 1L << seedBits;
                if (!unsigned && random.nextBoolean()) value = -value;
            } else {
                double u = random.nextDouble();
                if (u < 0.35 && seedBits + twosSoFar < maxTwos) {
                    value = 2;
                    two = 1;
                } else if (u < 0.55 && !unsigned) {
                    value = -1;
                } else {
                    value = 1;
                }
            }
            if (floating) data.floats[r][c] = value;
            else data.ints[r][c] = value;
            return two;
        }

        INDArray array(Values data, int rank) {
            int rows = floating ? data.floats.length : data.ints.length;
            long[] shape = rank == 1 ? new long[]{rows} : new long[]{rows, data.columns};
            if (floating) {
                double[] flat = new double[rows * data.columns];
                for (int r = 0; r < rows; r++)
                    for (int c = 0; c < data.columns; c++) flat[r * data.columns + c] = data.floats[r][c];
                try (INDArray wide = Nd4j.createFromArray(flat)) {
                    INDArray shaped = wide.reshape('c', shape);
                    return type == DataType.DOUBLE ? shaped.dup() : shaped.castTo(type);
                }
            }
            long[] flat = new long[rows * data.columns];
            for (int r = 0; r < rows; r++)
                for (int c = 0; c < data.columns; c++) flat[r * data.columns + c] = data.ints[r][c];
            // LONG -> narrower integer casts keep the low bits; every value is inside its type.
            try (INDArray wide = Nd4j.createFromArray(flat)) {
                INDArray shaped = wide.reshape('c', shape);
                return type == DataType.LONG ? shaped.dup() : shaped.castTo(type);
            }
        }

        /** A row-major array of {@code shape} (rank 1 or 2) holding one value, made with the casts {@link #array} uses. */
        INDArray filled(long[] shape, long intValue, double floatValue) {
            int rows = (int) shape[0];
            int columns = shape.length == 1 ? 1 : (int) shape[1];
            Values values = new Values(this, rows, columns);
            for (int r = 0; r < rows; r++) {
                if (floating) Arrays.fill(values.floats[r], floatValue);
                else Arrays.fill(values.ints[r], intValue);
            }
            return array(values, shape.length);
        }

        String fold(Reduce reduce, boolean sorted, Values data, List<Integer> members, int c) {
            if (members.isEmpty()) {
                if (reduce == Reduce.PROD) return floating ? describe(1.0) : describe(1L);
                if (sorted || reduce == Reduce.SUM) return floating ? describe(0.0) : describe(0L);
                if (reduce == Reduce.MAX) return floating ? describe(-highestFloat()) : describe(lowestInt());
                return floating ? describe(highestFloat()) : describe(highestInt());
            }
            if (floating) {
                double acc = data.floats[members.get(0)][c];
                for (int i = 1; i < members.size(); i++) {
                    double v = data.floats[members.get(i)][c];
                    switch (reduce) {
                        case MAX: if (v > acc) acc = v; break;
                        case MIN: if (v < acc) acc = v; break;
                        case SUM: acc += v; break;
                        case PROD: acc *= v; break;
                        default: throw new IllegalArgumentException("Unknown reduction " + reduce);
                    }
                }
                return describe(acc);
            }
            long acc = data.ints[members.get(0)][c];
            for (int i = 1; i < members.size(); i++) {
                long v = data.ints[members.get(i)][c];
                switch (reduce) {
                    case MAX: if (compare(v, acc) > 0) acc = v; break;
                    case MIN: if (compare(v, acc) < 0) acc = v; break;
                    case SUM: acc += v; break;
                    case PROD: acc *= v; break;
                    default: throw new IllegalArgumentException("Unknown reduction " + reduce);
                }
            }
            return describe(acc);
        }

        String describe(Values data, int r, int c) {
            return floating ? describe(data.floats[r][c]) : describe(data.ints[r][c]);
        }

        String describe(INDArray array, int rank, int r, int c) {
            if (floating) return describe(rank == 1 ? array.getDouble(r) : array.getDouble(r, c));
            return describe(rank == 1 ? array.getLong(r) : array.getLong(r, c));
        }

        String describe(long value) {
            return unsigned && bits == 64 ? Long.toUnsignedString(value) : Long.toString(value);
        }

        /** Distinguishes -0.0 from 0.0 and names infinities. */
        String describe(double value) {
            return Double.toString(value);
        }
    }
}
