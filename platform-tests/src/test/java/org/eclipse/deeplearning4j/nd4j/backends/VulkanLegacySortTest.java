/* ******************************************************************************
 * This program and the accompanying materials are made available under the
 * terms of the Apache License, Version 2.0 which is available at
 * https://www.apache.org/licenses/LICENSE-2.0.
 * SPDX-License-Identifier: Apache-2.0
 ******************************************************************************/
package org.eclipse.deeplearning4j.nd4j.backends;

import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.Timeout;
import org.junit.jupiter.api.function.Executable;
import org.junit.jupiter.api.parallel.Isolated;
import org.nd4j.common.tests.tags.TagNames;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.CustomOp;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.api.ops.executioner.OpExecutioner;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.nativeblas.NativeOps;
import org.nd4j.nativeblas.OpaqueNDArray;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Random;
import java.util.concurrent.TimeUnit;
import java.util.function.UnaryOperator;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.fail;
import static org.junit.jupiter.api.Assumptions.assumeTrue;
import static org.nd4j.linalg.indexing.NDArrayIndex.all;
import static org.nd4j.linalg.indexing.NDArrayIndex.interval;
import static org.nd4j.linalg.indexing.NDArrayIndex.point;

/**
 * The six legacy sorts (legacy_sort, legacy_sort_tad, legacy_sort_by_key, legacy_sort_by_value,
 * legacy_sort_tad_by_key, legacy_sort_tad_by_value) on the Vulkan backend, checked element by element against a
 * Java reference sort of the values the device actually holds.
 *
 * <p>The Vulkan kernels follow the CUDA design: the full-array sorts run CUDA's bitonicArbitraryStep network (any
 * length, one dispatch per pass), and the TAD sorts run CUDA's oesTad odd-even transposition sort with one workgroup
 * per row, caching the row in workgroup memory when it fits and sorting it in global memory when it does not.
 * Floating-point keys order NaN after every number, so NaN is last ascending and first descending, and infinities
 * sort as the largest and smallest numbers. The Java reference is {@link Arrays#sort(double[])}, whose
 * {@link Double#compare} order is exactly that order for the values these tests generate (they never produce
 * negative zero).
 *
 * <p>Pair sorts carry a second array whose ties are unordered (bitonic and odd-even transposition are not stable),
 * so their check is that the sort array matches the reference and that each TAD holds the same multiset of
 * (sort key, carried value) pairs before and after.
 *
 * <p>Two paths reach the kernels. {@link Path#NATIVE} is the in-place NativeOps entry the ND4J API uses
 * ({@code Nd4j.sort} and the factory's dimension sort, and NativeOps sortByValue/sortTadByKey/sortTadByValue).
 * NativeOps in Java declares no sortByKey, so legacy_sort_by_key always runs as a custom op; on this path it runs in
 * place. {@link Path#CUSTOM_OP} runs the declarable op out of place, which also exercises the kernel's copy stage
 * and checks the inputs are left unchanged. BOOL runs on both paths: every legacy_sort op admits BOOL inputs and
 * outputs, matching the CPU and CUDA dispatch over the common (BOOL plus numeric) types.
 *
 * <p>Each test runs every case, then fails with the list of failed cases. Cases with a DOUBLE operand run only when
 * the current device enables shaderFloat64 and shaderInt64 on its logical device ({@link VulkanTestDevices#isFp64Enabled});
 * operands are built and read back on the host, so no other case depends on fp64 compute.
 */
@Tag(TagNames.VULKAN)
@Isolated("Runs device-wide sorts of up to 2^20 elements")
public class VulkanLegacySortTest {
    private static final DataType[] NUMERIC = {DataType.DOUBLE, DataType.FLOAT, DataType.HALF, DataType.BFLOAT16,
            DataType.INT8, DataType.UINT8, DataType.INT16, DataType.UINT16, DataType.INT32, DataType.UINT32,
            DataType.INT64, DataType.UINT64};
    private static final DataType[] EVERY = withBool(NUMERIC);
    private static final DataType[] FLOATS = {DataType.DOUBLE, DataType.FLOAT, DataType.HALF, DataType.BFLOAT16};
    /** Lengths around the bitonic network's padding boundaries, plus 2^19 and 2^20 (powers of two above 2^18). */
    private static final int[] LENGTHS = {1, 2, 3, 7, 8, 1000, 1024, 262145, 1 << 19, 1 << 20};
    private static final int[] DTYPE_LENGTHS = {1, 2, 3, 7, 8, 1000, 1024, 262145};
    private static final int[] PAIR_DTYPE_LENGTHS = {3, 1000, 4097};
    private static final int[] CUSTOM_OP_LENGTHS = {1, 3, 1000, 262145};
    /** The {@code descending} flag of each run. */
    private static final boolean[] DIRECTIONS = {false, true};
    private static final View WHOLE = new View("whole array", 0, a -> a);

    private NativeOps ops;
    private final List<String> failures = new ArrayList<>();
    private int cases;
    /** The current device's shaderFloat64/shaderInt64 probe, read on the first DOUBLE case. */
    private Boolean fp64Enabled;
    /** DOUBLE cases skipped because the current device does not enable shaderFloat64/shaderInt64. */
    private int fp64Skipped;

    private enum Variant {
        SORT("legacy_sort", false, false, false),
        SORT_TAD("legacy_sort_tad", true, false, false),
        SORT_BY_KEY("legacy_sort_by_key", false, true, false),
        SORT_BY_VALUE("legacy_sort_by_value", false, true, true),
        SORT_TAD_BY_KEY("legacy_sort_tad_by_key", true, true, false),
        SORT_TAD_BY_VALUE("legacy_sort_tad_by_value", true, true, true);

        final String opName;
        final boolean tad;
        final boolean pair;
        /** The second operand (values) is the one compared; the first (keys) is carried. */
        final boolean byValue;

        Variant(String opName, boolean tad, boolean pair, boolean byValue) {
            this.opName = opName;
            this.tad = tad;
            this.pair = pair;
            this.byValue = byValue;
        }
    }

    private enum Path {
        /** In place through NativeOps (legacy_sort_by_key: an in-place custom op). */
        NATIVE,
        /** Out of place through the declarable custom op. */
        CUSTOM_OP
    }

    /** A view of the parent array the sort runs on; rank 0 means the view is the parent itself. */
    private static final class View {
        final String name;
        final int rank;
        final UnaryOperator<INDArray> select;

        View(String name, int rank, UnaryOperator<INDArray> select) {
            this.name = name;
            this.rank = rank;
            this.select = select;
        }
    }

    @BeforeEach
    public void requireVulkan() {
        assumeTrue(Nd4j.getExecutioner().type() == OpExecutioner.ExecutionerType.VULKAN, "Needs the Vulkan backend");
        ops = Nd4j.getNativeOps();
        assumeTrue(ops.getAvailableDevices() >= 1, "Needs a Vulkan device");
    }

    /** Every full-array variant at every length, FLOAT sort keys carrying INT32. */
    @Test
    @Timeout(value = 30, unit = TimeUnit.MINUTES)
    public void fullArraySortsEveryLength() {
        for (int length : LENGTHS) {
            for (boolean descending : DIRECTIONS) {
                sortCase(Variant.SORT, Path.NATIVE, DataType.FLOAT, null, shape(length), null, WHOLE, descending,
                        false);
                sortCase(Variant.SORT_BY_KEY, Path.NATIVE, DataType.FLOAT, DataType.INT32, shape(length), null, WHOLE,
                        descending, false);
                sortCase(Variant.SORT_BY_VALUE, Path.NATIVE, DataType.FLOAT, DataType.INT32, shape(length), null,
                        WHOLE, descending, false);
            }
        }
        for (int length : CUSTOM_OP_LENGTHS) {
            for (boolean descending : DIRECTIONS) {
                for (Variant variant : new Variant[]{Variant.SORT, Variant.SORT_BY_KEY, Variant.SORT_BY_VALUE}) {
                    sortCase(variant, Path.CUSTOM_OP, DataType.FLOAT, variant.pair ? DataType.INT32 : null,
                            shape(length), null, WHOLE, descending, false);
                }
            }
        }
        report();
    }

    /** legacy_sort of every numeric type and BOOL: f16/bf16 compare widened to f32, signed and unsigned integers. */
    @Test
    @Timeout(value = 30, unit = TimeUnit.MINUTES)
    public void fullArraySortEveryDtype() {
        for (DataType type : EVERY) {
            for (int length : DTYPE_LENGTHS) {
                for (boolean descending : DIRECTIONS) {
                    sortCase(Variant.SORT, Path.NATIVE, type, null, shape(length), null, WHOLE, descending, false);
                }
            }
        }
        for (DataType type : NUMERIC) {
            for (int length : new int[]{7, 1025}) {
                for (boolean descending : DIRECTIONS) {
                    sortCase(Variant.SORT, Path.CUSTOM_OP, type, null, shape(length), null, WHOLE, descending, false);
                }
            }
        }
        report();
    }

    /** sortByKey and sortByValue with every type as the compared array and as the carried array. */
    @Test
    @Timeout(value = 30, unit = TimeUnit.MINUTES)
    public void pairSortsEveryDtype() {
        for (Variant variant : new Variant[]{Variant.SORT_BY_KEY, Variant.SORT_BY_VALUE}) {
            for (DataType type : EVERY) {
                for (int length : PAIR_DTYPE_LENGTHS) {
                    for (boolean descending : DIRECTIONS) {
                        pairDtypeCases(variant, Path.NATIVE, type, shape(length), null, descending);
                    }
                }
            }
            for (DataType type : NUMERIC) {
                for (boolean descending : DIRECTIONS) {
                    pairDtypeCases(variant, Path.CUSTOM_OP, type, shape(1000), null, descending);
                }
            }
        }
        report();
    }

    /** The TAD variants along each single dimension and several dimension sets of 2D, 3D and 4D arrays. */
    @Test
    @Timeout(value = 30, unit = TimeUnit.MINUTES)
    public void tadSortsAlongEachDimension() {
        List<long[]> shapes = new ArrayList<>();
        List<long[][]> dimensionSets = new ArrayList<>();
        for (int length : new int[]{1, 2, 3, 7, 8, 1000, 1024}) {
            shapes.add(new long[]{3, length});
            dimensionSets.add(new long[][]{{0}, {1}});
        }
        shapes.add(new long[]{5, 37});
        dimensionSets.add(new long[][]{{0}, {1}});
        shapes.add(new long[]{3, 4, 33});
        dimensionSets.add(new long[][]{{0}, {1}, {2}, {0, 1}, {1, 2}, {0, 2}});
        shapes.add(new long[]{2, 3, 4, 5});
        dimensionSets.add(new long[][]{{0}, {1}, {2}, {3}, {1, 3}, {0, 2, 3}});
        for (int s = 0; s < shapes.size(); s++) {
            for (long[] dims : dimensionSets.get(s)) {
                for (Variant variant : new Variant[]{Variant.SORT_TAD, Variant.SORT_TAD_BY_KEY,
                        Variant.SORT_TAD_BY_VALUE}) {
                    for (Path path : Path.values()) {
                        for (boolean descending : DIRECTIONS) {
                            sortCase(variant, path, DataType.FLOAT, variant.pair ? DataType.INT32 : null,
                                    shapes.get(s), dims, WHOLE, descending, false);
                        }
                    }
                }
            }
        }
        report();
    }

    /** The TAD variants with every type as the compared array and as the carried array. */
    @Test
    @Timeout(value = 30, unit = TimeUnit.MINUTES)
    public void tadSortsEveryDtype() {
        long[] shape = {6, 129};
        for (long[] dims : new long[][]{{0}, {1}}) {
            for (DataType type : EVERY) {
                for (boolean descending : DIRECTIONS) {
                    sortCase(Variant.SORT_TAD, Path.NATIVE, type, null, shape, dims, WHOLE, descending, false);
                    pairDtypeCases(Variant.SORT_TAD_BY_KEY, Path.NATIVE, type, shape, dims, descending);
                    pairDtypeCases(Variant.SORT_TAD_BY_VALUE, Path.NATIVE, type, shape, dims, descending);
                }
            }
        }
        for (DataType type : NUMERIC) {
            for (boolean descending : DIRECTIONS) {
                sortCase(Variant.SORT_TAD, Path.CUSTOM_OP, type, null, shape, new long[]{1}, WHOLE, descending,
                        false);
                pairDtypeCases(Variant.SORT_TAD_BY_KEY, Path.CUSTOM_OP, type, shape, new long[]{1}, descending);
                pairDtypeCases(Variant.SORT_TAD_BY_VALUE, Path.CUSTOM_OP, type, shape, new long[]{1}, descending);
            }
        }
        report();
    }

    /**
     * Rows of 72-80 KB, more than any device's maxComputeSharedMemorySize this backend targets (48-64 KB), so oesTad
     * sorts them in global memory; the 36 KB rows next to them are cached in workgroup memory.
     */
    @Test
    @Timeout(value = 30, unit = TimeUnit.MINUTES)
    public void tadSortsRowsLargerThanWorkgroupMemory() {
        long[] row = {1};
        for (boolean descending : DIRECTIONS) {
            for (Path path : Path.values()) {
                sortCase(Variant.SORT_TAD, path, DataType.FLOAT, null, new long[]{2, 20000}, row, WHOLE, descending,
                        false);
                sortCase(Variant.SORT_TAD, path, DataType.DOUBLE, null, new long[]{2, 9000}, row, WHOLE, descending,
                        false);
                sortCase(Variant.SORT_TAD_BY_KEY, path, DataType.FLOAT, DataType.INT64, new long[]{3, 6000}, row,
                        WHOLE, descending, false);
                sortCase(Variant.SORT_TAD_BY_VALUE, path, DataType.FLOAT, DataType.INT64, new long[]{3, 6000}, row,
                        WHOLE, descending, false);
                sortCase(Variant.SORT_TAD_BY_KEY, path, DataType.FLOAT, DataType.INT64, new long[]{3, 3000}, row,
                        WHOLE, descending, false);
            }
            sortCase(Variant.SORT_TAD, Path.NATIVE, DataType.FLOAT, null, new long[]{2, 20000}, row, WHOLE,
                    descending, true);
        }
        report();
    }

    /**
     * Sorts of views: an offset row, a strided column, strided and two-dimensional blocks and a transpose. The in-place
     * path must leave every element of the parent outside the view unchanged; the out-of-place path must leave the
     * inputs unchanged.
     */
    @Test
    @Timeout(value = 30, unit = TimeUnit.MINUTES)
    public void viewSorts() {
        long[] parent = {6, 40};
        View[] views = {
                new View("row 2", 1, a -> a.get(point(2), all())),
                new View("column 3", 1, a -> a.get(all(), point(3))),
                new View("row 1, every other column", 1, a -> a.get(point(1), interval(0, 2, 40))),
                new View("rows 1-4 x columns 5-30", 2, a -> a.get(interval(1, 5), interval(5, 31))),
                new View("every third column from 1", 2, a -> a.get(all(), interval(1, 3, 40))),
                new View("transpose", 2, INDArray::transpose)
        };
        for (View view : views) {
            for (Path path : Path.values()) {
                for (boolean descending : DIRECTIONS) {
                    sortCase(Variant.SORT, path, DataType.FLOAT, null, parent, null, view, descending, false);
                    sortCase(Variant.SORT_BY_KEY, path, DataType.FLOAT, DataType.INT32, parent, null, view,
                            descending, false);
                    sortCase(Variant.SORT_BY_VALUE, path, DataType.FLOAT, DataType.INT32, parent, null, view,
                            descending, false);
                    for (int dim = 0; dim < view.rank; dim++) {
                        long[] dims = {dim};
                        sortCase(Variant.SORT_TAD, path, DataType.FLOAT, null, parent, dims, view, descending, false);
                        sortCase(Variant.SORT_TAD_BY_KEY, path, DataType.FLOAT, DataType.INT32, parent, dims, view,
                                descending, false);
                        sortCase(Variant.SORT_TAD_BY_VALUE, path, DataType.FLOAT, DataType.INT32, parent, dims, view,
                                descending, false);
                    }
                }
            }
        }
        report();
    }

    /** NaN sorts after every number and the infinities sort as the extreme numbers, in every variant and float type. */
    @Test
    @Timeout(value = 30, unit = TimeUnit.MINUTES)
    public void nanOrdering() {
        double nan = Double.NaN;
        double inf = Double.POSITIVE_INFINITY;
        double[] input = {nan, 1, -inf, nan, 0, inf, -2};
        double[] ascending = {-inf, -2, 0, 1, inf, nan, nan};
        double[] descending = {nan, nan, inf, 1, 0, -2, -inf};
        for (DataType type : FLOATS) {
            if (skipWithoutFp64(type)) {
                continue;
            }
            check("Nd4j.sort " + type + " ascending with NaN", () -> {
                INDArray x = Nd4j.create(input, new long[]{input.length}, type);
                Nd4j.sort(x, true);
                assertArrayEquals(ascending, read(x));
            });
            check("Nd4j.sort " + type + " descending with NaN", () -> {
                INDArray x = Nd4j.create(input, new long[]{input.length}, type);
                Nd4j.sort(x, false);
                assertArrayEquals(descending, read(x));
            });
        }
        for (DataType type : FLOATS) {
            for (Variant variant : Variant.values()) {
                for (int length : new int[]{7, 1000, 1025}) {
                    long[] shape = variant.tad ? new long[]{4, length} : shape(length);
                    long[] dims = variant.tad ? new long[]{1} : null;
                    for (boolean descendingRun : DIRECTIONS) {
                        sortCase(variant, Path.NATIVE, type, variant.pair ? DataType.INT32 : null, shape, dims, WHOLE,
                                descendingRun, true);
                        if (length == 1000) {
                            sortCase(variant, Path.CUSTOM_OP, type, variant.pair ? DataType.INT32 : null, shape,
                                    dims, WHOLE, descendingRun, true);
                        }
                    }
                }
            }
        }
        report();
    }

    /** {@code type} as the compared array carrying INT64 and itself, and as the carried array under FLOAT keys. */
    private void pairDtypeCases(Variant variant, Path path, DataType type, long[] shape, long[] dims,
                                boolean descending) {
        sortCase(variant, path, type, DataType.INT64, shape, dims, WHOLE, descending, false);
        if (type != DataType.INT64) {
            sortCase(variant, path, type, type, shape, dims, WHOLE, descending, false);
        }
        if (type != DataType.FLOAT) {
            sortCase(variant, path, DataType.FLOAT, type, shape, dims, WHOLE, descending, false);
        }
    }

    /**
     * Sorts a fresh array (or a view of one) and checks it against the Java reference.
     *
     * @param sortType  type of the compared array: the keys, or for the by-value variants the values
     * @param otherType type of the carried array of a pair sort; ignored otherwise
     * @param shape     shape of the parent array
     * @param dims      TAD dimensions of the view, for the TAD variants
     * @param nans      put NaN and both infinities into the compared array
     */
    private void sortCase(Variant variant, Path path, DataType sortType, DataType otherType, long[] shape,
                          long[] dims, View view, boolean descending, boolean nans) {
        String name = variant.opName + " " + path + " sort=" + sortType + (variant.pair ? " carried=" + otherType : "")
                + " shape=" + Arrays.toString(shape) + (variant.tad ? " dims=" + Arrays.toString(dims) : "")
                + (view == WHOLE ? "" : " view=" + view.name) + (descending ? " descending" : " ascending")
                + (nans ? " with NaN/Inf" : "");
        if (skipWithoutFp64(sortType, variant.pair ? otherType : null)) {
            return;
        }
        check(name, () -> {
            Random random = new Random(name.hashCode());
            DataType keyType = variant.byValue ? otherType : sortType;
            DataType valueType = variant.byValue ? sortType : otherType;
            INDArray keysParent = array(keyType, shape, nans && !variant.byValue, random);
            INDArray valuesParent = variant.pair ? array(valueType, shape, nans && variant.byValue, random) : null;
            double[] keysBefore = read(keysParent);
            double[] valuesBefore = variant.pair ? read(valuesParent) : null;
            int[] map = viewPositions(shape, view);

            INDArray keys = view.select.apply(keysParent);
            INDArray values = variant.pair ? view.select.apply(valuesParent) : null;
            long[] viewShape = keys.shape();
            INDArray[] out = execute(variant, path, keys, values, dims, descending);

            double[] keysIn = gather(keysBefore, map);
            double[] valuesIn = variant.pair ? gather(valuesBefore, map) : null;
            double[] keysOut = read(out[0]);
            double[] valuesOut = variant.pair ? read(out[1]) : null;
            int[][] tads = tadPositions(viewShape, variant.tad ? dims : allDimensions(viewShape.length));
            double[] sortIn = variant.byValue ? valuesIn : keysIn;
            double[] sortOut = variant.byValue ? valuesOut : keysOut;
            assertSorted(sortIn, sortOut, tads, descending);
            if (variant.pair) {
                assertSamePairs(sortIn, variant.byValue ? keysIn : valuesIn, sortOut,
                        variant.byValue ? keysOut : valuesOut, tads);
            }

            if (out[0] == keys) {
                if (view != WHOLE) {
                    assertOutsideViewUnchanged("keys", keysBefore, read(keysParent), map);
                    if (variant.pair) {
                        assertOutsideViewUnchanged("values", valuesBefore, read(valuesParent), map);
                    }
                }
            } else {
                assertArrayEquals(keysBefore, read(keysParent), "the out-of-place sort changed its keys input");
                if (variant.pair) {
                    assertArrayEquals(valuesBefore, read(valuesParent),
                            "the out-of-place sort changed its values input");
                }
            }
        });
    }

    /** Runs the sort and returns its {keys, values} outputs (the inputs themselves for an in-place sort). */
    private INDArray[] execute(Variant variant, Path path, INDArray keys, INDArray values, long[] dims,
                               boolean descending) {
        if (path == Path.CUSTOM_OP || variant == Variant.SORT_BY_KEY) {
            boolean inPlace = path == Path.NATIVE;
            INDArray outKeys = inPlace ? keys : Nd4j.createUninitialized(keys.dataType(), keys.shape(), 'c');
            INDArray outValues = values == null ? null
                    : inPlace ? values : Nd4j.createUninitialized(values.dataType(), values.shape(), 'c');
            DynamicCustomOp.DynamicCustomOpsBuilder builder =
                    DynamicCustomOp.builder(variant.opName).addBooleanArguments(descending);
            if (variant.pair) {
                builder.addInputs(keys, values).addOutputs(outKeys, outValues);
            } else {
                builder.addInputs(keys).addOutputs(outKeys);
            }
            if (variant.tad) {
                builder.addIntegerArguments(dims);
            }
            Nd4j.getExecutioner().exec((CustomOp) builder.build());
            return new INDArray[]{outKeys, outValues};
        }

        ops.clearLastError();
        switch (variant) {
            case SORT:
                Nd4j.getNDArrayFactory().sort(keys, descending);
                break;
            case SORT_TAD:
                Nd4j.getNDArrayFactory().sort(keys, descending, dims);
                break;
            default:
                try (OpaqueNDArray k = OpaqueNDArray.fromINDArrayUncached(keys);
                     OpaqueNDArray v = OpaqueNDArray.fromINDArrayUncached(values)) {
                    if (variant == Variant.SORT_BY_VALUE) {
                        ops.sortByValue(null, k, v, descending);
                    } else {
                        try (OpaqueNDArray d = OpaqueNDArray.fromINDArrayUncached(Nd4j.createFromArray(dims))) {
                            if (variant == Variant.SORT_TAD_BY_KEY) {
                                ops.sortTadByKey(null, k, v, d, descending);
                            } else {
                                ops.sortTadByValue(null, k, v, d, descending);
                            }
                        }
                    }
                }
                break;
        }
        assertNoNativeError(variant.opName);
        return new INDArray[]{keys, values};
    }

    /** A {@code shape} array of {@code type} holding values that span the type's range, with duplicates. */
    private static INDArray array(DataType type, long[] shape, boolean nans, Random random) {
        double[] values = new double[(int) length(shape)];
        for (int i = 0; i < values.length; i++) {
            values[i] = sample(type, random);
            if (nans) {
                switch (random.nextInt(8)) {
                    case 0:
                        values[i] = Double.NaN;
                        break;
                    case 1:
                        values[i] = Double.POSITIVE_INFINITY;
                        break;
                    case 2:
                        values[i] = Double.NEGATIVE_INFINITY;
                        break;
                    default:
                        break;
                }
            }
        }
        // Converted to {@code type} on the host: a device DOUBLE->type cast would make every case need fp64.
        return Nd4j.create(values, shape, type);
    }

    /**
     * One value exactly representable in {@code type}. UINT8, UINT16 and UINT32 include values with the top bit set,
     * so a signed compare would misorder them; INT64 and UINT64 stay within 2^53 so the double reference is exact.
     * The switch names the enum constants behind the INT8/UINT8/INT16/INT32/INT64 aliases.
     */
    private static double sample(DataType type, Random random) {
        switch (type) {
            case BOOL:
                return random.nextInt(2);
            case BYTE:
                return random.nextInt(256) - 128;
            case UBYTE:
                return random.nextInt(256);
            case SHORT:
                return random.nextInt(65536) - 32768;
            case UINT16:
                return random.nextInt(65536);
            case INT:
                return random.nextInt();
            case UINT32:
                return random.nextInt() & 0xFFFFFFFFL;
            case LONG:
                return random.nextLong() >> 11;
            case UINT64:
                return random.nextLong() >>> 11;
            case HALF:
                return (random.nextInt(4001) - 2000) / 2.0;
            case BFLOAT16:
                return (random.nextInt(401) - 200) / 2.0;
            default:
                return (random.nextInt(80001) - 40000) / 4.0;
        }
    }

    /** The array's values in its C order, as doubles (widened on the host, never by a device DOUBLE cast). */
    private static double[] read(INDArray array) {
        INDArray copy = array.dup('c');
        return copy.reshape(copy.length()).toDoubleVector();
    }

    /** For each element of the view in its C order, the C-order position of that element in the parent. */
    private static int[] viewPositions(long[] parentShape, View view) {
        int length = (int) length(parentShape);
        if (view == WHOLE) {
            int[] identity = new int[length];
            for (int i = 0; i < length; i++) {
                identity[i] = i;
            }
            return identity;
        }
        double[] iota = new double[length];
        for (int i = 0; i < length; i++) {
            iota[i] = i;
        }
        double[] positions = read(view.select.apply(Nd4j.create(iota, parentShape, DataType.INT32)));
        int[] map = new int[positions.length];
        for (int i = 0; i < positions.length; i++) {
            map[i] = (int) positions[i];
        }
        return map;
    }

    private static double[] gather(double[] values, int[] positions) {
        double[] result = new double[positions.length];
        for (int i = 0; i < positions.length; i++) {
            result[i] = values[positions[i]];
        }
        return result;
    }

    /** The C-order positions of each TAD's elements, each TAD in its own C order over {@code dims}. */
    private static int[][] tadPositions(long[] shape, long[] dims) {
        int rank = shape.length;
        long[] strides = new long[rank];
        long stride = 1;
        for (int i = rank - 1; i >= 0; i--) {
            strides[i] = stride;
            stride *= shape[i];
        }
        boolean[] inTad = new boolean[rank];
        for (long dim : dims) {
            inTad[(int) dim] = true;
        }
        int tadRank = 0;
        for (boolean in : inTad) {
            tadRank += in ? 1 : 0;
        }
        int[] tadDims = new int[tadRank];
        int[] outerDims = new int[rank - tadRank];
        long inner = 1;
        long outer = 1;
        for (int i = 0, t = 0, o = 0; i < rank; i++) {
            if (inTad[i]) {
                tadDims[t++] = i;
                inner *= shape[i];
            } else {
                outerDims[o++] = i;
                outer *= shape[i];
            }
        }
        int[][] result = new int[(int) outer][(int) inner];
        for (int o = 0; o < outer; o++) {
            long base = 0;
            long rest = o;
            for (int k = outerDims.length - 1; k >= 0; k--) {
                int dim = outerDims[k];
                base += (rest % shape[dim]) * strides[dim];
                rest /= shape[dim];
            }
            for (int i = 0; i < inner; i++) {
                long offset = base;
                rest = i;
                for (int k = tadDims.length - 1; k >= 0; k--) {
                    int dim = tadDims[k];
                    offset += (rest % shape[dim]) * strides[dim];
                    rest /= shape[dim];
                }
                result[o][i] = (int) offset;
            }
        }
        return result;
    }

    /** {@code out} is {@code in} with each TAD sorted: NaN last ascending and first descending. */
    private static void assertSorted(double[] in, double[] out, int[][] tads, boolean descending) {
        double[] expected = in.clone();
        for (int[] tad : tads) {
            double[] segment = new double[tad.length];
            for (int i = 0; i < tad.length; i++) {
                segment[i] = in[tad[i]];
            }
            Arrays.sort(segment);
            for (int i = 0; i < tad.length; i++) {
                expected[tad[i]] = segment[descending ? tad.length - 1 - i : i];
            }
        }
        int mismatches = 0;
        int first = -1;
        for (int i = 0; i < expected.length; i++) {
            if (Double.compare(expected[i], out[i]) != 0) {
                if (first < 0) {
                    first = i;
                }
                mismatches++;
            }
        }
        if (mismatches > 0) {
            fail(mismatches + " of " + expected.length + " sorted elements differ from the Java reference; first at"
                    + " element " + first + ": expected " + expected[first] + ", actual " + out[first]);
        }
    }

    /** Each TAD holds the same multiset of (sort key, carried value) pairs before and after the sort. */
    private static void assertSamePairs(double[] sortIn, double[] carriedIn, double[] sortOut, double[] carriedOut,
                                        int[][] tads) {
        for (int t = 0; t < tads.length; t++) {
            int[] before = pairOrder(sortIn, carriedIn, tads[t]);
            int[] after = pairOrder(sortOut, carriedOut, tads[t]);
            for (int i = 0; i < before.length; i++) {
                if (Double.compare(sortIn[before[i]], sortOut[after[i]]) != 0
                        || Double.compare(carriedIn[before[i]], carriedOut[after[i]]) != 0) {
                    fail("TAD " + t + " does not carry its values with their keys: pair (" + sortIn[before[i]] + ", "
                            + carriedIn[before[i]] + ") became (" + sortOut[after[i]] + ", "
                            + carriedOut[after[i]] + ")");
                }
            }
        }
    }

    /** The TAD's positions ordered by (sort key, carried value). */
    private static int[] pairOrder(double[] sortKeys, double[] carried, int[] tad) {
        Integer[] order = new Integer[tad.length];
        for (int i = 0; i < tad.length; i++) {
            order[i] = tad[i];
        }
        Arrays.sort(order, (a, b) -> {
            int byKey = Double.compare(sortKeys[a], sortKeys[b]);
            return byKey != 0 ? byKey : Double.compare(carried[a], carried[b]);
        });
        int[] result = new int[tad.length];
        for (int i = 0; i < tad.length; i++) {
            result[i] = order[i];
        }
        return result;
    }

    private static void assertOutsideViewUnchanged(String operand, double[] before, double[] after, int[] map) {
        boolean[] inView = new boolean[before.length];
        for (int position : map) {
            inView[position] = true;
        }
        for (int i = 0; i < before.length; i++) {
            if (!inView[i] && Double.compare(before[i], after[i]) != 0) {
                fail("the in-place sort of a view changed " + operand + " parent element " + i + " outside the view: "
                        + before[i] + " became " + after[i]);
            }
        }
    }

    private void assertNoNativeError(String call) {
        int code = ops.lastErrorCode();
        String message = ops.lastErrorMessage();
        ops.clearLastError();
        assertEquals(0, code, () -> call + " failed: " + message);
    }

    /** Runs one case, recording a failure instead of stopping the test. */
    private void check(String name, Executable body) {
        cases++;
        try {
            body.execute();
        } catch (VirtualMachineError e) {
            throw e;
        } catch (Throwable t) {
            ops.clearLastError();
            String message = String.valueOf(t.getMessage());
            if (message.length() > 400) {
                message = message.substring(0, 400) + "...";
            }
            failures.add(name + ": " + (t instanceof AssertionError ? "" : t.getClass().getSimpleName() + ": ")
                    + message);
        }
    }

    private void report() {
        if (!failures.isEmpty()) {
            fail(failures.size() + " of " + cases + " cases failed:\n" + String.join("\n", failures)
                    + (fp64Skipped == 0 ? "" : "\n(" + fp64Skipped
                    + " DOUBLE cases skipped: the device does not enable shaderFloat64/shaderInt64)"));
        }
    }

    /**
     * True, counting the case as skipped, when one of {@code types} is DOUBLE and the current device does not enable
     * shaderFloat64 and shaderInt64 (the honest hardware-capability skip). A probe failure (-1) fails the test.
     */
    private boolean skipWithoutFp64(DataType... types) {
        boolean needsFp64 = false;
        for (DataType type : types) {
            needsFp64 |= VulkanTestDevices.requiresFp64(type);
        }
        if (!needsFp64) {
            return false;
        }
        if (fp64Enabled == null) {
            fp64Enabled = VulkanTestDevices.isFp64Enabled(ops, Nd4j.getAffinityManager().getDeviceForCurrentThread());
        }
        if (fp64Enabled) {
            return false;
        }
        fp64Skipped++;
        return true;
    }

    private static long[] shape(int length) {
        return new long[]{length};
    }

    private static long[] allDimensions(int rank) {
        long[] dims = new long[rank];
        for (int i = 0; i < rank; i++) {
            dims[i] = i;
        }
        return dims;
    }

    private static long length(long[] shape) {
        long length = 1;
        for (long dim : shape) {
            length *= dim;
        }
        return length;
    }

    private static DataType[] withBool(DataType[] types) {
        DataType[] result = Arrays.copyOf(types, types.length + 1);
        result[types.length] = DataType.BOOL;
        return result;
    }
}
