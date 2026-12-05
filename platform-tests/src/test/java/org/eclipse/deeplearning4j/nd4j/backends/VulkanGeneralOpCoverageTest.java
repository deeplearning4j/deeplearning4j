/* ******************************************************************************
 * This program and the accompanying materials are made available under the
 * terms of the Apache License, Version 2.0 which is available at
 * https://www.apache.org/licenses/LICENSE-2.0.
 * SPDX-License-Identifier: Apache-2.0
 ******************************************************************************/
package org.eclipse.deeplearning4j.nd4j.backends;

import org.bytedeco.javacpp.Pointer;
import org.eclipse.deeplearning4j.nd4j.linalg.rng.PhiloxReference;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.function.Executable;
import org.junit.jupiter.api.parallel.Isolated;
import org.nd4j.common.tests.tags.TagNames;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.buffer.HybridDataBuffer;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.CustomOp;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.api.ops.Op;
import org.nd4j.linalg.api.ops.executioner.OpExecutioner;
import org.nd4j.linalg.api.ops.impl.transforms.any.Assign;
import org.nd4j.linalg.api.ops.impl.transforms.comparison.CompareAndReplace;
import org.nd4j.linalg.api.ops.impl.transforms.comparison.CompareAndSet;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.indexing.INDArrayIndex;
import org.nd4j.linalg.indexing.conditions.Condition;
import org.nd4j.linalg.indexing.conditions.Conditions;
import org.nd4j.nativeblas.NativeOps;
import org.nd4j.nativeblas.NativeOpsHolder;
import org.nd4j.nativeblas.OpaqueNDArray;
import org.nd4j.nativeblas.VulkanNativeOps;

import java.time.Duration;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Set;
import java.util.TreeSet;
import java.util.function.IntConsumer;

import static org.junit.jupiter.api.Assertions.*;
import static org.junit.jupiter.api.Assumptions.assumeTrue;
import static org.nd4j.linalg.indexing.NDArrayIndex.all;
import static org.nd4j.linalg.indexing.NDArrayIndex.interval;

/**
 * General custom ops the Vulkan backend lowers through its general-op stages (Where, where_np, pad, mirror_pad, fill,
 * sequence_mask, in_top_k, the bitwise family, scatter_nd_update, the scatter_* family with its checkIndices error,
 * scatter_update, layer_norm_bp, xw_plus_b, tensormmul, unique,
 * unique_with_counts, listdiff, linear_copy, bitcast, cast to FLOAT8), the legacy invocations the Vulkan executor must accept
 * (CompareAndSet as pairwise 12, scalar 33 and transform-same 13, CompareAndReplace as pairwise 13, ClipByValue as
 * transform-same 19, NormP's p argument, reduce3 accumulator seeds) and the single-rank collectives (grouped
 * Send/Recv, AllReduce, ReduceScatter). Every result is checked against the CPU formula of the op's generic
 * implementation, computed here independently, for each dtype the CPU op declares, with operands that are new host
 * arrays, strided views (every other element of a larger parent, whose untouched elements must keep their values)
 * and arrays whose only current copy is on the device. Empty operands are checked to be no-ops, as on CUDA. Each
 * test runs every case on every device, then fails with the list of failed cases.
 */
@Tag(TagNames.VULKAN)
@Isolated("Changes the native thread device")
public class VulkanGeneralOpCoverageTest {
    private static final Duration TIMEOUT = Duration.ofMinutes(10);
    private static final double EXACT = 0;
    private static final long[] NO_I = new long[0];
    private static final double[] NO_T = new double[0];
    private static final boolean[] NO_B = new boolean[0];

    private static final DataType[] FLOATS = {DataType.FLOAT, DataType.DOUBLE, DataType.HALF, DataType.BFLOAT16};
    private static final DataType[] NUMERIC = {DataType.FLOAT, DataType.DOUBLE, DataType.HALF, DataType.BFLOAT16,
            DataType.INT, DataType.LONG};
    private static final DataType[] INTEGERS = {DataType.INT, DataType.LONG};
    /** tensormmul.cpp DECLARE_TYPES: FLOAT32, DOUBLE and HALF. */
    private static final DataType[] TENSORMMUL_TYPES = {DataType.FLOAT, DataType.DOUBLE, DataType.HALF};

    // Legacy op numbers from legacy_ops.h, for the invocations only NativeOps reaches.
    private static final int SCALAR_COMPARE_AND_SET = 33;
    private static final int TRANSFORM_SAME_CLIP_BY_VALUE = 19;
    private static final int REDUCE_FLOAT_NORM_P = 6;
    private static final int[] REDUCE3_OPS = {0, 1, 2};
    private static final String[] REDUCE3_NAMES = {"ManhattanDistance", "EuclideanDistance", "CosineSimilarity"};

    // The collective ABI's datatype codes (ncclDataType_t, as NcclCommunicator.dataTypeToNative sends them).
    private static final DataType[] NCCL_TYPES = {DataType.HALF, DataType.BYTE, DataType.INT, DataType.FLOAT,
            DataType.UBYTE, DataType.DOUBLE, DataType.LONG, DataType.BFLOAT16};
    private static final int[] NCCL_CODES = {1, 2, 3, 5, 6, 7, 9, 16};
    private static final int NCCL_SUM = 0;

    /** CompareAndSet/CompareAndReplace inputs: both signs, zero, a value equal to a comparand, NaN and infinities. */
    private static final double[] MATCH_VALUES =
            {-4, -1, 0, 2.5, 3, Double.NaN, Double.POSITIVE_INFINITY, Double.NEGATIVE_INFINITY};
    /** The second operand of the pairwise forms: each mode's condition holds on some elements and not on others. */
    private static final double[] MATCH_OTHERS =
            {10, Double.NaN, Double.NEGATIVE_INFINITY, 2.5, -7, 3, 0.5, Double.POSITIVE_INFINITY};

    private VulkanNativeOps ops;
    private int homeDevice;
    private final List<String> failures = new ArrayList<>();
    private int cases;
    /** Devices whose DOUBLE (and f64-evaluated) cases were skipped: they do not enable shaderFloat64/shaderInt64. */
    private final Set<Integer> fp64SkippedDevices = new TreeSet<>();
    /** Devices whose INT64 cases are unavailable because shaderInt64 is not enabled. */
    private final Set<Integer> int64SkippedDevices = new TreeSet<>();

    /** Where an operand's elements are when the op runs. */
    private enum Layout {
        /** A new array written on the host. */
        CONTIGUOUS,
        /** Every other element along the last dimension of a larger parent, written on the host. */
        STRIDED_VIEW,
        /** A new array written by an op, so only its device copy is current. */
        DEVICE_NEWEST
    }

    /** An operand, and for a strided view the parent whose other elements must keep {@code background}. */
    private static final class Placed {
        final INDArray array;
        final INDArray parent;
        final double background;

        Placed(INDArray array, INDArray parent, double background) {
            this.array = array;
            this.parent = parent;
            this.background = background;
        }
    }

    /** The value of the element at C-order position {@code k}, whose coordinates are {@code c}. */
    @FunctionalInterface
    private interface Cell {
        double at(int k, long[] c);
    }

    @BeforeEach
    void setUp() {
        assumeTrue(Nd4j.getExecutioner().type() == OpExecutioner.ExecutionerType.VULKAN, "Needs the Vulkan backend");
        ops = NativeOpsHolder.getInstance().getVulkanNativeOps();
        assumeTrue(ops.getAvailableDevices() >= 1, "Needs a Vulkan device");
        homeDevice = Nd4j.getAffinityManager().getDeviceForCurrentThread();
    }

    // ── Where / where_np (generic/boolean/where.cpp, where_np.cpp) ───────────────────────────────────────────────
    @Test
    void matrixBandsLoadScalarControlsAndPreserveViewParents() {
        final long[] shape = {2, 3, 4};
        final double[] x = values(shape, (k, c) -> k + 1);
        run(() -> forEachDevice(device -> {
            for (DataType type : admitted(device, NUMERIC)) {
                for (Layout layout : Layout.values()) {
                    for (int[] bands : new int[][]{{1, 1}, {-1, 0}, {0, -1}, {-1, -1}}) {
                        double[] expected = values(shape, (k, c) ->
                                (bands[0] < 0 || c[1] - c[2] <= bands[0]) &&
                                (bands[1] < 0 || c[2] - c[1] <= bands[1]) ? x[k] : 0);
                        check("band " + type + " " + layout + " " + Arrays.toString(bands), () -> {
                            Placed out = output(type, shape, layout);
                            INDArray payload = place(type, shape, x, layout).array;
                            custom("matrix_band_part", arrays(payload), arrays(out.array),
                                    new long[]{bands[0], bands[1]}, NO_T, NO_B);
                            assertPlaced("IArg bands", out, expected, EXACT);
                            custom("matrix_band_part", arrays(payload,
                                    place(DataType.INT, new long[0], new double[]{bands[0]}, Layout.DEVICE_NEWEST).array,
                                    place(DataType.INT, new long[0], new double[]{bands[1]}, Layout.DEVICE_NEWEST).array),
                                    arrays(out.array), NO_I, NO_T, NO_B);
                            assertPlaced("device bands", out, expected, EXACT);
                        });
                    }
                }
            }
        }));
    }

    /**
     * matrix_band_part.cpp reads bound tensors of any integer type with e<LongType>(0) (unsigned types zero-extend)
     * and raises "lower diagonal count %lld should be negative (keep all) or at most %lld." (then the upper one)
     * when a non-negative bound is above sizeAt(-2) (sizeAt(-1)), TF's rule. The Vulkan stage raises that text from a device
     * status word and leaves the output untouched; valid bounds of every width still run.
     */
    @Test
    void matrixBandTensorBoundsRaiseTheOpErrorAndLeaveTheOutput() {
        final long[] shape = {2, 3, 4};
        final double[] x = values(shape, (k, c) -> k + 1);
        final String lowerError = "matrix_band_part: lower diagonal count %d should be negative (keep all) or at most 3.";
        final String upperError = "matrix_band_part: upper diagonal count %d should be negative (keep all) or at most 4.";
        final DataType[] boundTypes = {DataType.BYTE, DataType.SHORT, DataType.INT, DataType.LONG, DataType.UBYTE,
                DataType.UINT16, DataType.UINT32, DataType.UINT64};
        run(() -> forEachDevice(device -> {
            final int int64Probe = ops.vulkanIsInt64Supported(device);
            assertTrue(int64Probe == 0 || int64Probe == 1,
                    "shaderInt64 capability probe failed for device " + device + ": " + int64Probe);
            for (DataType boundType : boundTypes) {
                // 64-bit bounds and UINT32 (zero-extended) are checked in a 64-bit status word.
                if ((boundType == DataType.LONG || boundType == DataType.UINT32 || boundType == DataType.UINT64)
                        && int64Probe == 0) {
                    int64SkippedDevices.add(device);
                    continue;
                }
                final boolean unsigned = boundType == DataType.UBYTE || boundType == DataType.UINT16
                        || boundType == DataType.UINT32 || boundType == DataType.UINT64;
                for (long[] bounds : new long[][]{{4, 0}, {1, 5}, {7, 9}, {-1, 5}}) {
                    final String expected = bounds[0] > 3 ? String.format(lowerError, bounds[0])
                            : String.format(upperError, bounds[1]);
                    if (unsigned && (bounds[0] < 0 || bounds[1] < 0)) {
                        continue;
                    }
                    check("band error " + boundType + " " + Arrays.toString(bounds) + " device " + device, () -> {
                        Placed out = output(DataType.FLOAT, shape, Layout.STRIDED_VIEW);
                        INDArray payload = place(DataType.FLOAT, shape, x, Layout.DEVICE_NEWEST).array;
                        Throwable thrown = assertThrows(Throwable.class, () -> custom("matrix_band_part",
                                arrays(payload, bound(boundType, bounds[0]), bound(boundType, bounds[1])),
                                arrays(out.array), NO_I, NO_T, NO_B));
                        assertErrorText(thrown, expected);
                        if (bounds[0] > 3) {
                            assertFalse(throwableText(thrown).contains("upper diagonal count"),
                                    "the lower bound is checked first");
                        }
                        clearLastErrorOnEveryDevice();
                        assertPlaced("rejected output", out, constant((int) length(shape), background(DataType.FLOAT)),
                                EXACT);
                    });
                }
                // The largest value of each narrow type: unsigned zero-extends past the matrix, signed is -1 (keep all).
                final long allOnes = boundType == DataType.UBYTE ? 255 : boundType == DataType.UINT16 ? 65535
                        : boundType == DataType.UINT32 ? 4294967295L : -1;
                if (boundType != DataType.UINT64) {
                    check("band all-ones " + boundType + " device " + device, () -> {
                        Placed out = output(DataType.FLOAT, shape, Layout.CONTIGUOUS);
                        INDArray payload = place(DataType.FLOAT, shape, x, Layout.CONTIGUOUS).array;
                        if (allOnes < 0) {
                            custom("matrix_band_part", arrays(payload, bound(boundType, allOnes), bound(boundType, 0)),
                                    arrays(out.array), NO_I, NO_T, NO_B);
                            assertPlaced("keep every lower band", out,
                                    values(shape, (k, c) -> c[2] - c[1] <= 0 ? x[k] : 0), EXACT);
                        } else {
                            Throwable thrown = assertThrows(Throwable.class, () -> custom("matrix_band_part",
                                    arrays(payload, bound(boundType, allOnes), bound(boundType, 0)),
                                    arrays(out.array), NO_I, NO_T, NO_B));
                            assertErrorText(thrown, String.format(lowerError, allOnes));
                            clearLastErrorOnEveryDevice();
                            assertPlaced("rejected output", out,
                                    constant((int) length(shape), background(DataType.FLOAT)), EXACT);
                        }
                    });
                }
                for (long[] bounds : new long[][]{{2, 3}, {0, 0}, {2, 0}, {0, 3}}) {
                    check("band valid " + boundType + " " + Arrays.toString(bounds) + " device " + device, () -> {
                        Placed out = output(DataType.FLOAT, shape, Layout.STRIDED_VIEW);
                        custom("matrix_band_part", arrays(place(DataType.FLOAT, shape, x, Layout.DEVICE_NEWEST).array,
                                bound(boundType, bounds[0]), bound(boundType, bounds[1])),
                                arrays(out.array), NO_I, NO_T, NO_B);
                        assertPlaced("valid bounds", out, values(shape, (k, c) ->
                                c[1] - c[2] <= bounds[0] && c[2] - c[1] <= bounds[1] ? x[k] : 0), EXACT);
                    });
                }
            }
            for (long[] bounds : new long[][]{{1, 4}, {5, 9}}) {
                check("band static out-of-range IArgs " + Arrays.toString(bounds) + " device " + device, () -> {
                    Placed out = output(DataType.FLOAT, shape, Layout.CONTIGUOUS);
                    Throwable thrown = assertThrows(Throwable.class, () -> custom("matrix_band_part",
                            arrays(place(DataType.FLOAT, shape, x, Layout.CONTIGUOUS).array), arrays(out.array),
                            bounds, NO_T, NO_B));
                    assertErrorText(thrown, bounds[0] >= 3 ? String.format(lowerError, bounds[0])
                            : String.format(upperError, bounds[1]));
                    clearLastErrorOnEveryDevice();
                    assertPlaced("rejected output", out, constant((int) length(shape), background(DataType.FLOAT)),
                            EXACT);
                });
            }
        }));
    }

    /**
     * llm_composed_ops.cpp gluImpl raises "GLU: last dimension must be even, got %lld" before its empty-input
     * return, so an odd last extent raises whether or not the halved output holds elements; an empty input with an
     * even last extent is a no-op.
     */
    @Test
    void gluOddLastExtentRaisesTheOpErrorEvenForAnEmptyOutput() {
        run(() -> forEachDevice(device -> {
            for (String op : new String[]{"swiglu", "geglu", "reglu"}) {
                for (long last : new long[]{1, 3}) {
                    final long[] shape = {2, last};
                    check(op + " odd last extent " + last + " device " + device, () -> {
                        INDArray x = place(DataType.FLOAT, shape, values(shape, (k, c) -> k + 1), Layout.CONTIGUOUS).array;
                        INDArray out = Nd4j.create(DataType.FLOAT, 2, last / 2);
                        Throwable thrown = assertThrows(Throwable.class,
                                () -> custom(op, arrays(x), arrays(out), NO_I, NO_T, NO_B));
                        assertErrorText(thrown, "GLU: last dimension must be even, got " + last);
                        clearLastErrorOnEveryDevice();
                    });
                }
                check(op + " empty even last extent device " + device, () -> {
                    INDArray out = Nd4j.create(DataType.FLOAT, 2, 0);
                    custom(op, arrays(Nd4j.create(DataType.FLOAT, 2, 0)), arrays(out), NO_I, NO_T, NO_B);
                    assertEquals(0, out.length(), "the output stays empty");
                });
            }
        }));
    }

    /** A host-written scalar band bound of {@code type} holding {@code value}'s low bits. */
    private static INDArray bound(DataType type, long value) {
        return Nd4j.scalar(type, value);
    }

    private static String throwableText(Throwable thrown) {
        StringBuilder text = new StringBuilder();
        for (Throwable current = thrown; current != null; current = current.getCause() == current ? null : current.getCause()) {
            text.append(current.getMessage()).append('\n');
        }
        return text.toString();
    }

    @Test
    void mergeMaxUsesStrictComparisonAcrossIndependentLayouts() {
        run(() -> forEachDevice(device -> {
            for (DataType type : admitted(device, FLOATS)) {
                for (Layout layout : Layout.values()) {
                    check("merge " + type + " " + layout, () -> {
                        INDArray a = place(type, new long[]{2, 3},
                                new double[]{-0.0, Double.NaN, Double.NEGATIVE_INFINITY, 1, 6, -3}, layout).array;
                        INDArray b = Nd4j.create(type, new long[]{2, 3}, 'f');
                        write(b, new double[]{0.0, Double.NaN, Double.NEGATIVE_INFINITY, 4, 2, -1});
                        INDArray c = place(type, new long[]{2, 3},
                                new double[]{0.0, Double.NaN, Double.NEGATIVE_INFINITY, 2, 3, -2}, Layout.DEVICE_NEWEST).array;
                        Placed out = output(type, new long[]{2, 3}, layout);
                        custom("mergemax", arrays(a, b, c), arrays(out.array), NO_I, NO_T, NO_B);
                        double maximum = type == DataType.HALF ? 65504.0 :
                                type == DataType.BFLOAT16 ? Math.scalb(255.0, 120) :
                                type == DataType.DOUBLE ? Double.MAX_VALUE : Float.MAX_VALUE;
                        assertPlaced("merge", out, new double[]{-0.0, -maximum, -maximum, 4, 6, -1}, EXACT);
                        assertEquals(Double.doubleToRawLongBits(-0.0),
                                Double.doubleToRawLongBits(out.array.getDouble(0, 0)), "strict tie keeps first -0");
                    });
                }
            }
        }));
    }

    @Test
    void mergeMaxIntegerIdentityAndInt64ComparisonsRemainExact() {
        run(() -> forEachDevice(device -> {
            check("narrow merge identity " + device, () -> {
                INDArray a = Nd4j.createFromArray((byte) -128, (byte) 7);
                INDArray b = Nd4j.createFromArray((byte) -128, (byte) 8);
                INDArray z = Nd4j.create(DataType.BYTE, 2);
                custom("mergemax", arrays(a, b), arrays(z), NO_I, NO_T, NO_B);
                assertEquals(-127, z.getLong(0), "native -max<BYTE>, not lowest<BYTE>");
                assertEquals(8, z.getLong(1));
            });
            for (DataType type : admitted(device, DataType.LONG)) {
                check("wide merge " + type, () -> {
                    long high = (1L << 53) + 7;
                    INDArray a = Nd4j.createFromArray(Long.MIN_VALUE, high);
                    INDArray b = Nd4j.createFromArray(Long.MIN_VALUE, high + 1);
                    INDArray z = Nd4j.create(DataType.LONG, 2);
                    custom("mergemax", arrays(a, b), arrays(z), NO_I, NO_T, NO_B);
                    assertEquals(-Long.MAX_VALUE, z.getLong(0));
                    assertEquals(high + 1, z.getLong(1));
                });
            }
        }));
    }

    @Test
    void reductionBpUsesIndependentGradientAndOutputStrides() {
        run(() -> forEachDevice(device -> {
            for (DataType type : admitted(device, FLOATS)) {
                for (Layout layout : Layout.values()) {
                    for (String name : new String[]{"reduce_sum_bp", "reduce_mean_bp"}) {
                        check(name + " " + type + " " + layout, () -> {
                            INDArray x = place(type, new long[]{2, 3},
                                    new double[]{9, 8, 7, 6, 5, 4}, Layout.DEVICE_NEWEST).array;
                            INDArray g = place(type, new long[]{2}, new double[]{3, 6}, Layout.STRIDED_VIEW).array;
                            Placed z = output(type, new long[]{2, 3}, layout);
                            double[] expected = name.equals("reduce_sum_bp")
                                    ? new double[]{3, 3, 3, 6, 6, 6} : new double[]{1, 1, 1, 2, 2, 2};
                            custom(name, arrays(x, g), arrays(z.array), new long[]{-1}, NO_T, NO_B);
                            assertPlaced("IArg BP", z, expected, EXACT);
                            INDArray axes = place(DataType.INT, new long[]{1}, new double[]{-1}, Layout.DEVICE_NEWEST).array;
                            custom(name, arrays(x, g, axes), arrays(z.array), NO_I, NO_T, NO_B);
                            assertPlaced("tensor BP", z, expected, EXACT);
                            INDArray numericAxes = Nd4j.createFromArray(-1.75f);
                            custom(name, arrays(x, g, numericAxes), arrays(z.array), NO_I, NO_T, NO_B);
                            assertPlaced("numeric axes truncate toward zero", z, expected, EXACT);
                            custom(name, arrays(x, g), arrays(z.array), new long[]{-1, -1}, NO_T, NO_B);
                            assertPlaced("duplicate geometry axes", z, expected, EXACT);
                            INDArray kept = Nd4j.create(type, new long[]{2, 1}, 'f');
                            write(kept, new double[]{3, 6});
                            custom(name, arrays(x, kept, axes), arrays(z.array), NO_I, NO_T, new boolean[]{true});
                            assertPlaced("keepDims BP", z, expected, EXACT);
                            INDArray emptyAxes = Nd4j.create(DataType.INT, new long[]{0});
                            INDArray scalar = Nd4j.scalar(type, 3);
                            double[] all = new double[6];
                            Arrays.fill(all, name.equals("reduce_sum_bp") ? 3 : 0.5);
                            custom(name, arrays(x, scalar, emptyAxes), arrays(z.array), NO_I, NO_T, NO_B);
                            assertPlaced("empty-axis BP reduces all", z, all, EXACT);
                            if (name.equals("reduce_mean_bp")) {
                                // N = x.length / gradO.length counts a repeated axis once.
                                INDArray nineThree = Nd4j.create(type, new long[]{2});
                                write(nineThree, new double[]{9, 3});
                                custom(name, arrays(x, nineThree), arrays(z.array), new long[]{1, 1}, NO_T, NO_B);
                                assertPlaced("mean counts a repeated axis once", z, new double[]{3, 3, 3, 1, 1, 1}, EXACT);
                                INDArray repeated = Nd4j.createFromArray(1, 1);
                                custom(name, arrays(x, nineThree, repeated), arrays(z.array), NO_I, NO_T, NO_B);
                                assertPlaced("live mean counts a repeated axis once", z, new double[]{3, 3, 3, 1, 1, 1}, EXACT);
                                // Every gradO, one element included: the mean stores 1/6 in
                                // gradI's type before multiplying by five.
                                INDArray five = Nd4j.create(type, new long[]{1});
                                write(five, new double[]{5});
                                custom(name, arrays(x, five), arrays(z.array), new long[]{-1}, NO_T, new boolean[]{true});
                                double scaleProduct = type == DataType.HALF ? 0.8330078125
                                        : type == DataType.BFLOAT16 ? 0.8359375
                                        : type == DataType.FLOAT ? (double)((float)(1.0/6) * 5.0f) : (1.0/6)*5;
                                Arrays.fill(all, scaleProduct);
                                assertPlaced("mean scale has output-storage rounding", z, all, EXACT);
                            }
                            // Non-keepDims reshape follows gradO's independent F order.
                            INDArray xf = Nd4j.create(type, new long[]{2, 3, 2});
                            INDArray gf = Nd4j.create(type, new long[]{3, 2}, 'f');
                            write(gf, new double[]{1, 2, 3, 4, 5, 6});
                            Placed zf = output(type, new long[]{2, 3, 2}, layout);
                            double[] reshaped = {1, 1, 5, 5, 4, 4, 3, 3, 2, 2, 6, 6};
                            if (name.equals("reduce_mean_bp"))
                                for (int i = 0; i < reshaped.length; ++i) reshaped[i] /= 2;
                            custom(name, arrays(xf, gf), arrays(zf.array), new long[]{-1}, NO_T, NO_B);
                            assertPlaced("F-order BP reshape", zf, reshaped, EXACT);
                        });
                    }
                }
            }
        }));
    }

    @Test
    void meanBpConvertsWideGradientToOutputTypeFirst() {
        run(() -> forEachDevice(device -> {
            if (admitted(device, DataType.LONG).length == 0) return;
            // Output is FLOAT: gradO converts to FLOAT (16777221 -> 16777220,
            // convertedGradientSignature), then times FLOAT(1/3), with no fp64
            // on any device.
            check("mixed scalar mean output-type arithmetic " + device, () -> {
                INDArray x = Nd4j.create(DataType.FLOAT, 3);
                INDArray g = Nd4j.scalar(DataType.LONG, 16777221L);
                Placed z = output(DataType.FLOAT, new long[]{3}, Layout.STRIDED_VIEW);
                custom("reduce_mean_bp", arrays(x, g), arrays(z.array), NO_I, NO_T, NO_B);
                assertPlaced("wide gradO converted before the scale", z, new double[]{5592407, 5592407, 5592407}, EXACT);
            });
        }));
    }

    @Test
    void reductionBpRejectsWideLiveAxesBeforeNarrowing() {
        run(() -> forEachDevice(device -> {
            for (DataType ignored : admitted(device, DataType.LONG)) {
                check("wide BP axis device " + device, () -> {
                    INDArray x = Nd4j.create(DataType.FLOAT, 2, 2);
                    INDArray g = Nd4j.scalar(1.0f);
                    INDArray z = Nd4j.create(DataType.FLOAT, 2, 2);
                    for (String name : new String[]{"reduce_sum_bp", "reduce_mean_bp"}) {
                        INDArray axis = Nd4j.createFromArray(1L << 32);
                        assertThrows(RuntimeException.class, () -> custom(name,
                                arrays(x, g, axis), arrays(z), NO_I, NO_T, NO_B));
                    }
                });
            }
        }));
    }

    @Test
    void customRandomUsesTheNativeCounterStreamAndAdvancesOnce() {
        run(() -> forEachDevice(device -> {
            var rng = Nd4j.getRandom();
            long oldRoot = rng.rootState(), oldNode = rng.nodeState();
            try {
                for (DataType type : admitted(device, DataType.FLOAT, DataType.DOUBLE)) {
                    for (Layout layout : Layout.values()) {
                        for (String name : new String[]{"random_normal", "random_exponential", "random_bernoulli", "randomuniform"}) {
                            check(name + " stream " + type + " " + layout, () -> {
                                rng.setStates(0x5DEECE66DL, 0x2545F4914F6CDD1DL);
                                INDArray shape = Nd4j.createFromArray(3L, 3L);
                                Placed z = output(type, new long[]{3, 3}, layout);
                                double[] parameters = name.equals("random_normal") ? new double[]{0.5, 1.25}
                                        : name.equals("randomuniform") ? new double[]{-2, 3}
                                        : new double[]{name.equals("random_bernoulli") ? 0.375 : 2.0};
                                for (int step = 0; step < 3; ++step) {
                                    long root = rng.rootState(), node = rng.nodeState();
                                    double[] expected = nativeRandomOracle(name, type, root, node, 9, parameters);
                                    custom(name, arrays(shape), arrays(z.array),
                                            name.equals("randomuniform") ? new long[]{type.toInt()} : NO_I,
                                            parameters, NO_B);
                                    assertPlaced(name + " step " + step, z, expected,
                                            name.equals("random_bernoulli") || name.equals("randomuniform") ? EXACT
                                                    : type == DataType.DOUBLE ? 6e-13 : 6e-6);
                                    assertEquals(root, rng.rootState(), "root seed must not advance");
                                    assertEquals(nativeRandomAdvance(node, 9), rng.nodeState(), "one native rewindH per draw");
                                }
                            });
                        }
                    }
                }
            } finally {
                rng.setStates(oldRoot, oldNode);
            }
        }));
    }

    @Test
    void customRandomPreservesNativeIeeeParametersAndUniformPrecedence() {
        run(() -> forEachDevice(device -> {
            var rng = Nd4j.getRandom();
            long oldRoot = rng.rootState(), oldNode = rng.nodeState();
            try {
                for (DataType type : admitted(device, DataType.FLOAT, DataType.DOUBLE)) {
                    check("custom RNG parameter boundaries " + type, () -> {
                        INDArray shape = Nd4j.createFromArray(9);
                        Placed z = output(type, new long[]{9}, Layout.STRIDED_VIEW);
                        for (double lambda : new double[]{-2, 0.0, -0.0, 1e300, Double.NaN,
                                Double.POSITIVE_INFINITY, Double.NEGATIVE_INFINITY}) {
                            rng.setStates(0x5DEECE66DL, 0x2545F4914F6CDD1DL);
                            long root = rng.rootState(), node = rng.nodeState();
                            double[] expected = nativeRandomOracle("random_exponential", type, root, node, 9, new double[]{lambda});
                            custom("random_exponential", arrays(shape), arrays(z.array), NO_I, new double[]{lambda}, NO_B);
                            double[] actual = read(z.array);
                            for (int i = 0; i < actual.length; ++i) {
                                if (Double.isNaN(expected[i])) assertTrue(Double.isNaN(actual[i]), "NaN lambda");
                                else if (Double.isInfinite(expected[i])) assertEquals(expected[i], actual[i], "unclamped zero lambda");
                                else if (expected[i] == 0) assertEquals(Double.doubleToRawLongBits(expected[i]),
                                        Double.doubleToRawLongBits(actual[i]), "signed zero lambda quotient");
                                else assertEquals(expected[i], actual[i], type == DataType.DOUBLE ? 6e-13 : 6e-6);
                            }
                            assertEquals(root, rng.rootState());
                            assertEquals(nativeRandomAdvance(node, 9), rng.nodeState());
                        }
                        for (double p : new double[]{-0.25, 1.25, Double.NaN, Double.POSITIVE_INFINITY}) {
                            rng.setStates(17, 31);
                            double[] expected = nativeRandomOracle("random_bernoulli", type, 17, 31, 9, new double[]{p});
                            custom("random_bernoulli", arrays(shape), arrays(z.array), NO_I, new double[]{p}, NO_B);
                            assertPlaced("native unclamped Bernoulli parameter", z, expected, EXACT);
                            assertEquals(17, rng.rootState());
                            assertEquals(nativeRandomAdvance(31, 9), rng.nodeState());
                        }
                        INDArray low = Nd4j.scalar(type, -2), high = Nd4j.scalar(type, 3);
                        for (boolean scalarArgs : new boolean[]{false, true}) {
                            rng.setStates(17, 31);
                            double[] parameters = scalarArgs ? new double[]{4, 4} : new double[]{-2, 3};
                            double[] expected = nativeRandomOracle("randomuniform", type, 17, 31, 9, parameters);
                            custom("randomuniform", arrays(shape, low, high), arrays(z.array), new long[]{type.toInt()},
                                    scalarArgs ? parameters : NO_T, NO_B);
                            assertPlaced("uniform TArg overrides tensor bounds", z, expected, EXACT);
                            assertEquals(17, rng.rootState());
                            assertEquals(nativeRandomAdvance(31, 9), rng.nodeState());
                        }
                    });
                }
            } finally {
                rng.setStates(oldRoot, oldNode);
            }
        }));
    }

    /**
     * randomuniform's IArg 1 is its seed (helpers::applySeedArgument): a non-zero seed fixes both generator states
     * before the draw, whatever they were, for TArg bounds and for min/max inputs alike, and the generator is left
     * advanced past the draw from the seeded states. Seed 0 keeps the context's generator.
     */
    @Test
    void customUniformSeedArgumentFixesTheStream() {
        run(() -> forEachDevice(device -> {
            var rng = Nd4j.getRandom();
            long oldRoot = rng.rootState(), oldNode = rng.nodeState();
            try {
                for (DataType type : admitted(device, DataType.FLOAT, DataType.DOUBLE)) {
                    for (Layout layout : Layout.values()) {
                        check("seeded randomuniform " + type + " " + layout, () -> {
                            INDArray shape = Nd4j.createFromArray(3L, 3L);
                            INDArray low = Nd4j.scalar(type, -2), high = Nd4j.scalar(type, 3);
                            double[] parameters = {-2, 3};
                            Placed z = output(type, new long[]{3, 3}, layout);
                            for (long seed : new long[]{42L, -7L, 1L + (1L << 40)}) {
                                long root = PhiloxReference.seededRoot(seed), node = PhiloxReference.seededNode(seed);
                                double[] expected = nativeRandomOracle("randomuniform", type, root, node, 9, parameters);
                                for (long start : new long[]{17L, 0x5DEECE66DL}) {
                                    rng.setStates(start, start ^ 31);
                                    custom("randomuniform", arrays(shape), arrays(z.array),
                                            new long[]{type.toInt(), seed}, parameters, NO_B);
                                    assertPlaced("TArg bounds, seed " + seed + ", start " + start, z, expected, EXACT);
                                    assertEquals(root, rng.rootState(), "the seed sets the root state");
                                    assertEquals(nativeRandomAdvance(node, 9), rng.nodeState(),
                                            "the draw advances the seeded node state once");

                                    rng.setStates(start, start ^ 31);
                                    custom("randomuniform", arrays(shape, low, high), arrays(z.array),
                                            new long[]{type.toInt(), seed}, NO_T, NO_B);
                                    assertPlaced("min/max inputs, seed " + seed + ", start " + start, z, expected, EXACT);
                                    assertEquals(root, rng.rootState(), "the seed sets the root state");
                                    assertEquals(nativeRandomAdvance(node, 9), rng.nodeState(),
                                            "the draw advances the seeded node state once");
                                }
                            }
                            rng.setStates(17, 31);
                            double[] unseeded = nativeRandomOracle("randomuniform", type, 17, 31, 9, parameters);
                            custom("randomuniform", arrays(shape), arrays(z.array),
                                    new long[]{type.toInt(), 0L}, parameters, NO_B);
                            assertPlaced("seed 0 draws from the context generator", z, unseeded, EXACT);
                            assertEquals(17, rng.rootState());
                            assertEquals(nativeRandomAdvance(31, 9), rng.nodeState());
                        });
                    }
                }
            } finally {
                rng.setStates(oldRoot, oldNode);
            }
        }));
    }

    static long nativeRandomAdvance(long node, long steps) {
        int low = (int)node, high = (int)(node >>> 32);
        high ^= low;
        long mixed = Integer.toUnsignedLong(Integer.rotateLeft(low, 26) ^ high ^ (high << 9))
                | ((long)Integer.rotateLeft(high, 13) << 32);
        return mixed ^ (steps ^ 0xdeadbeefL);
    }

    /**
     * RandomGenerator::relativeT&lt;T&gt;(counter) (libnd4j graph/RandomGenerator.h): Philox4x32-10
     * via {@link PhiloxReference}. DOUBLE draws the 52-bit fraction from the full 64-bit block;
     * every narrower float type draws the 23-bit float fraction.
     */
    private static double nativeCounterUniform(DataType type, long root, long node, int counter) {
        return type == DataType.DOUBLE
                ? PhiloxReference.uniformDouble(root, node, counter)
                : PhiloxReference.uniformFloat(root, node, counter);
    }

    private static double rngRound(DataType type, double value) {
        return type == DataType.FLOAT ? (double)(float)value : value;
    }

    static double[] nativeRandomOracle(String name, DataType type, long root, long node,
                                                int length, double[] parameters) {
        double[] result = new double[length];
        for (int e = 0; e < length; ++e) {
            double u = nativeCounterUniform(type, root, node, e);
            if (name.equals("random_bernoulli")) {
                result[e] = rngRound(type, parameters[0]) >= u ? 1 : 0;
            } else if (name.equals("randomuniform")) {
                double low = rngRound(type, parameters[0]), high = rngRound(type, parameters[1]);
                double width = rngRound(type, high - low);
                result[e] = rngRound(type, low + rngRound(type, u * width));
            } else if (name.equals("random_exponential")) {
                double x = type == DataType.DOUBLE ? Double.MIN_NORMAL + u * (1 - 2*Double.MIN_NORMAL) : u;
                double negLog = -rngRound(type, Math.log(x == 0 ? rngRound(type, 1e-5) : x));
                result[e] = negLog <= 0 ? 0 : rngRound(type, negLog / rngRound(type, parameters[0]));
            } else {
                int middle = (length + 1) / 2;
                int pair = e < middle ? e : e - middle;
                double epsilon = rngRound(type, 1e-5), width = rngRound(type, 1 - epsilon);
                double r0 = rngRound(type, epsilon + rngRound(type, nativeCounterUniform(type, root, node, pair) * width));
                double r1 = rngRound(type, epsilon + rngRound(type, nativeCounterUniform(type, root, node, pair + middle) * width));
                double radius = rngRound(type, Math.sqrt(rngRound(type, -2 * rngRound(type, Math.log(r0)))));
                double angle = rngRound(type, rngRound(type, 2 * rngRound(type, Math.PI)) * r1);
                double trig = rngRound(type, e < middle ? Math.cos(angle) : Math.sin(angle));
                double standard = rngRound(type, radius * trig);
                result[e] = rngRound(type, rngRound(type, standard * rngRound(type, parameters[1])) + rngRound(type, parameters[0]));
            }
        }
        return result;
    }

    @Test
    void polygammaChecksDomainsAndWidensLowPrecisionViews() {
        run(() -> forEachDevice(device -> {
            for (DataType type : admitted(device, FLOATS)) {
                for (Layout layout : Layout.values()) {
                    check("polygamma " + type + " " + layout, () -> {
                        INDArray n = Nd4j.create(type, new long[]{2, 2}, 'f');
                        write(n, new double[]{0, 1, 2, 3});
                        INDArray x = place(type, new long[]{2, 2},
                                new double[]{0.5, 1, 2, 4}, Layout.STRIDED_VIEW).array;
                        Placed z = output(type, new long[]{2, 2}, layout);
                        custom("polygamma", arrays(n, x), arrays(z.array), NO_I, NO_T, NO_B);
                        double[] expected = {-0.5772156649015329 - 2*Math.log(2), Math.PI*Math.PI/6,
                                -2*(1.2020569031595942854 - 1),
                                6*(Math.pow(Math.PI, 4)/90 - 1 - 1.0/16 - 1.0/81)};
                        double tolerance = type == DataType.DOUBLE ? 2e-13 :
                                type == DataType.FLOAT ? 5e-6 : type == DataType.HALF ? 0.003 : 0.02;
                        assertPlaced("polygamma independent oracle", z, expected, tolerance);
                        INDArray fractional = place(type, new long[]{1}, new double[]{0.5}, Layout.DEVICE_NEWEST).array;
                        INDArray positive = place(type, new long[]{1}, new double[]{1}, Layout.DEVICE_NEWEST).array;
                        INDArray scalarOut = Nd4j.create(type, 1);
                        custom("polygamma", arrays(fractional, positive), arrays(scalarOut), NO_I, NO_T, NO_B);
                        assertTrue(Double.isNaN(scalarOut.getDouble(0)), "fractional order must produce NaN");
                        INDArray negative = Nd4j.createFromArray(-1.0).castTo(type);
                        assertThrows(RuntimeException.class, () -> custom("polygamma", arrays(negative, positive),
                                arrays(scalarOut), NO_I, NO_T, NO_B));
                        INDArray zero = Nd4j.createFromArray(0.0).castTo(type);
                        assertThrows(RuntimeException.class, () -> custom("polygamma", arrays(zero, zero),
                                arrays(scalarOut), NO_I, NO_T, NO_B));
                    });
                }
            }
        }));
    }

    @Test
    void stackCopiesInt64ValuesWithoutFloatingCoercion() {
        run(() -> forEachDevice(device -> {
            for (DataType type : admitted(device, DataType.LONG)) {
                check("stack " + type, () -> {
                    long high = (1L << 53) + 7;
                    INDArray a = Nd4j.createFromArray(high, Long.MIN_VALUE + 1);
                    INDArray b = Nd4j.createFromArray(high + 1, Long.MAX_VALUE);
                    INDArray out = Nd4j.create(DataType.LONG, 2, 2);
                    custom("stack", arrays(a, b), arrays(out), new long[]{1}, NO_T, NO_B);
                    assertEquals(high, out.getLong(0, 0));
                    assertEquals(high + 1, out.getLong(0, 1));
                    assertEquals(Long.MIN_VALUE + 1, out.getLong(1, 0));
                    assertEquals(Long.MAX_VALUE, out.getLong(1, 1));
                });
            }
        }));
    }

    @Test
    void integerMatchConditionBoolCoversAllModesExactly() {
        double[] values = {-16777217, -3, 0, 2, 3, 16777217};
        run(() -> forEachDevice(device -> {
            for (Layout layout : Layout.values()) {
                for (Condition condition : everyConditionMode()) {
                    int mode = condition.conditionType().index;
                    check("integer predicate " + mode + " " + layout, () -> {
                        INDArray x = place(DataType.INT, new long[]{values.length}, values, layout).array;
                        double compare = (int) condition.getValue();
                        double eps = (int) condition.epsThreshold();
                        double[] expected = new double[values.length];
                        for (int i = 0; i < expected.length; ++i)
                            expected[i] = (mode == 14 ||
                                    (mode < 14 && holds(values[i], compare, eps, mode))) ? 1 : 0;
                        INDArray out = x.match(condition.getValue(), condition);
                        assertEquals(DataType.BOOL, out.dataType());
                        assertPlaced("predicate", new Placed(out, null, 0), expected, EXACT);
                    });
                }
            }
            check("integer exact > 2^24", () -> {
                INDArray x = Nd4j.createFromArray(16777216, 16777217, 16777218);
                assertPlaced("exact", new Placed(x.match(16777217, Conditions.equals(16777217)), null, 0),
                        new double[]{0, 1, 0}, EXACT);
            });
        }));
    }

    @Test
    void linspaceReadsChangedDeviceEndpointsCountAndEndSpecified() {
        run(() -> forEachDevice(device -> {
            // NDArray::linspace evaluates start + step * e in double for every output type,
            // so the Vulkan kernel computes in f64 and needs shaderFloat64 even for FLOAT.
            if (!VulkanTestDevices.isFp64Enabled(ops, device)) {
                fp64SkippedDevices.add(device);
                return;
            }
            for (DataType type : admitted(device, FLOATS)) {
                check("linspace " + type, () -> {
                    INDArray start = place(type, new long[0], new double[]{2}, Layout.DEVICE_NEWEST).array;
                    INDArray end = place(type, new long[0], new double[]{10}, Layout.DEVICE_NEWEST).array;
                    INDArray count = Nd4j.scalar(DataType.INT, 5);
                    Placed out = output(type, new long[]{5}, Layout.STRIDED_VIEW);
                    custom("lin_space", arrays(start, end, count), arrays(out.array), NO_I, NO_T, NO_B);
                    assertPlaced("end defaults true", out, new double[]{2, 4, 6, 8, 10}, EXACT);
                    start.assign(3);
                    end.assign(2);
                    custom("lin_space", arrays(start, end, count), arrays(out.array), NO_I, NO_T, new boolean[]{false});
                    assertPlaced("step override", out, new double[]{3, 5, 7, 9, 11}, EXACT);
                    INDArray single = Nd4j.create(type, 1);
                    custom("lin_space", arrays(start, end, Nd4j.scalar(DataType.INT, 1)), arrays(single),
                            NO_I, NO_T, new boolean[]{true});
                    assertEquals(3, single.getDouble(0), EXACT);
                });
            }
        }));
    }

    /** range.cpp's helper reads start and delta as e&lt;T&gt;(0) wherever their newest copy lives. */
    @Test
    void rangeReadsChangedDeviceStartAndDelta() {
        run(() -> forEachDevice(device -> {
            for (DataType type : admitted(device, NUMERIC)) {
                check("range " + type, () -> {
                    INDArray start = place(type, new long[0], new double[]{2}, Layout.DEVICE_NEWEST).array;
                    INDArray limit = place(type, new long[0], new double[]{12}, Layout.CONTIGUOUS).array;
                    INDArray delta = place(type, new long[0], new double[]{2}, Layout.DEVICE_NEWEST).array;
                    Placed out = output(type, new long[]{5}, Layout.STRIDED_VIEW);
                    custom("range", arrays(start, limit, delta), arrays(out.array), NO_I, NO_T, NO_B);
                    assertPlaced("start 2 delta 2", out, new double[]{2, 4, 6, 8, 10}, EXACT);
                    start.assign(3);
                    limit.assign(8);
                    delta.assign(1);
                    custom("range", arrays(start, limit, delta), arrays(out.array), NO_I, NO_T, NO_B);
                    assertPlaced("start 3 delta 1", out, new double[]{3, 4, 5, 6, 7}, EXACT);
                });
            }
        }));
    }

    @Test
    void normalizedNativeVarianceKeepsAxesSeparateFromBiasCorrection() {
        run(() -> forEachDevice(device -> check("normalized stats " + device, () -> {
            INDArray x = Nd4j.createFromArray(1f, 2f, 4f);
            assertEquals(7.0 / 3.0, x.varNumber(true).doubleValue(), 1e-6);
            assertEquals(14.0 / 9.0, x.varNumber(false).doubleValue(), 1e-6);
            INDArray matrix = Nd4j.createFromArray(new float[][]{{1, 2, 4}, {2, 4, 8}});
            assertArrayEquals(new double[]{7.0 / 3.0, 28.0 / 3.0}, matrix.var(true, 1).toDoubleVector(), 1e-5);
        })));
    }

    @Test
    void halfExpm1SaturatesWithoutDiscardingWideComputation() {
        run(() -> forEachDevice(device -> check("HALF expm1 device " + device, () -> {
            INDArray input = place(DataType.HALF, new long[]{4},
                    new double[]{12, 88, -20, 0.125}, Layout.DEVICE_NEWEST).array;
            INDArray result = Nd4j.math().expm1(input);
            assertEquals(DataType.HALF, result.dataType());
            assertEquals(65504, result.getDouble(0), EXACT);
            assertEquals(65504, result.getDouble(1), EXACT);
            assertEquals(-1, result.getDouble(2), EXACT);
            assertEquals(roundTrip(DataType.HALF, Math.expm1(0.125)), result.getDouble(3), EXACT);
        })));
    }


    /**
     * Where with three inputs: z = condition ? x : y, with the condition and y broadcast to x's shape, and with a
     * rank-1 condition as a TAD mask over dimension 0 (where.cpp _whereTad).
     */
    @Test
    void whereSelectsBroadcastAndTadMaskedValues() {
        long[] shape = {3, 4};
        double[] x = values(shape, (k, c) -> 1 + k);
        double[] cond = values(shape, (k, c) -> (c[0] + c[1]) % 3 == 0 ? 1 : 0);
        double[] yRow = values(new long[]{4}, (k, c) -> -(10 + k));
        double[] broadcast = values(shape, (k, c) -> cond[k] != 0 ? x[k] : yRow[(int) c[1]]);
        double[] tadCond = {1, 0, 1};
        double[] y = values(shape, (k, c) -> -(20 + k));
        double[] tad = values(shape, (k, c) -> tadCond[(int) c[0]] != 0 ? x[k] : y[k]);
        run(() -> forEachDevice(device -> {
            for (DataType type : admitted(device, NUMERIC)) {
                for (Layout layout : Layout.values()) {
                    String name = "device " + device + ", " + type + ", " + layout;
                    check(name + ", broadcast condition and y row", () -> {
                        Placed z = output(type, shape, layout);
                        custom("Where", arrays(place(DataType.BOOL, shape, cond, layout).array,
                                place(type, shape, x, layout).array, place(type, new long[]{4}, yRow, layout).array),
                                arrays(z.array), NO_I, NO_T, NO_B);
                        assertPlaced("z", z, broadcast, EXACT);
                    });
                    check(name + ", rank-1 TAD mask", () -> {
                        Placed z = output(type, shape, layout);
                        custom("Where", arrays(place(DataType.BOOL, new long[]{3}, tadCond, layout).array,
                                place(type, shape, x, layout).array, place(type, shape, y, layout).array),
                                arrays(z.array), NO_I, NO_T, NO_B);
                        assertPlaced("z", z, tad, EXACT);
                    });
                }
            }
        }));
    }

    /** Where with one input: the [numTrue, rank] LONG coordinates of the true elements in C order. */
    @Test
    void whereReturnsCoordinatesOfTrueElements() {
        long[][] shapes = {{3, 4}, {2, 2, 3}};
        run(() -> forEachDevice(device -> {
            for (long[] shape : shapes) {
                double[] cond = values(shape, (k, c) -> k % 3 == 1 || k == 0 ? 1 : 0);
                double[] expected = trueCoordinates(cond, shape);
                long numTrue = expected.length / shape.length;
                for (Layout layout : Layout.values()) {
                    check("device " + device + ", condition " + Arrays.toString(shape) + ", " + layout, () -> {
                        Placed z = output(DataType.LONG, new long[]{numTrue, shape.length}, layout);
                        custom("Where", arrays(place(DataType.BOOL, shape, cond, layout).array), arrays(z.array),
                                NO_I, NO_T, NO_B);
                        assertPlaced("coordinates", z, expected, EXACT);
                    });
                }
            }
            check("device " + device + ", all-false condition into an empty [0, 2] output", () -> {
                INDArray z = Nd4j.create(DataType.LONG, 0, 2);
                custom("Where", arrays(Nd4j.create(DataType.BOOL, 3, 4)), arrays(z), NO_I, NO_T, NO_B);
                assertEquals(0, z.length(), "the output stays empty");
            });
        }));
    }

    /**
     * where_np (where_np.cpp): a condition shaped like x takes masked values from y in C order (or from a scalar y),
     * a rank-1 condition is a TAD mask (z = condition ? x : y), and one input returns one LONG coordinate vector per
     * dimension.
     */
    @Test
    void whereNpMatchesItsThreeForms() {
        long[] shape = {3, 4};
        double[] x = values(shape, (k, c) -> 1 + k);
        double[] cond = values(shape, (k, c) -> (c[0] * 4 + c[1]) % 3 == 1 ? 1 : 0);
        int numTrue = (int) Arrays.stream(cond).filter(v -> v != 0).count();
        double[] y = values(new long[]{numTrue}, (k, c) -> 100 + k);
        double[] fromArray = new double[x.length];
        double[] fromScalar = new double[x.length];
        for (int k = 0, used = 0; k < x.length; k++) {
            fromArray[k] = cond[k] != 0 ? y[used++] : x[k];
            fromScalar[k] = cond[k] != 0 ? -9 : x[k];
        }
        double[] tadCond = {0, 1, 1};
        double[] other = values(shape, (k, c) -> -(20 + k));
        double[] tad = values(shape, (k, c) -> tadCond[(int) c[0]] != 0 ? x[k] : other[k]);
        double[] coordinates = trueCoordinates(cond, shape);
        double[] rows = new double[numTrue];
        double[] columns = new double[numTrue];
        for (int i = 0; i < numTrue; i++) {
            rows[i] = coordinates[2 * i];
            columns[i] = coordinates[2 * i + 1];
        }
        run(() -> forEachDevice(device -> {
            for (DataType type : admitted(device, NUMERIC)) {
                for (Layout layout : Layout.values()) {
                    String name = "device " + device + ", " + type + ", " + layout;
                    check(name + ", y consumed in C order", () -> {
                        Placed z = output(type, shape, layout);
                        custom("where_np", arrays(place(DataType.BOOL, shape, cond, layout).array,
                                place(type, shape, x, layout).array, place(type, new long[]{numTrue}, y, layout).array),
                                arrays(z.array), NO_I, NO_T, NO_B);
                        assertPlaced("z", z, fromArray, EXACT);
                    });
                    check(name + ", scalar y", () -> {
                        Placed z = output(type, shape, layout);
                        custom("where_np", arrays(place(DataType.BOOL, shape, cond, layout).array,
                                place(type, shape, x, layout).array, Nd4j.scalar(type, -9.0)),
                                arrays(z.array), NO_I, NO_T, NO_B);
                        assertPlaced("z", z, fromScalar, EXACT);
                    });
                    check(name + ", rank-1 TAD mask", () -> {
                        Placed z = output(type, shape, layout);
                        custom("where_np", arrays(place(DataType.BOOL, new long[]{3}, tadCond, layout).array,
                                place(type, shape, x, layout).array, place(type, shape, other, layout).array),
                                arrays(z.array), NO_I, NO_T, NO_B);
                        assertPlaced("z", z, tad, EXACT);
                    });
                }
            }
            for (Layout layout : Layout.values()) {
                check("device " + device + ", " + layout + ", coordinate vectors", () -> {
                    Placed zRows = output(DataType.LONG, new long[]{numTrue}, layout);
                    Placed zColumns = output(DataType.LONG, new long[]{numTrue}, layout);
                    custom("where_np", arrays(place(DataType.BOOL, shape, cond, layout).array),
                            arrays(zRows.array, zColumns.array), NO_I, NO_T, NO_B);
                    assertPlaced("rows", zRows, rows, EXACT);
                    assertPlaced("columns", zColumns, columns, EXACT);
                });
            }
        }));
    }

    // ── pad / mirror_pad (generic/transforms/pad.cpp, mirrorPad.cpp; helpers pad / mirrorPad_) ────────────────────

    /** pad's CONSTANT (from a T argument and from a value input), REFLECT and SYMMETRIC modes, and an empty input. */
    @Test
    void padMatchesEveryMode() {
        long[] xShape = {3, 4};
        long[][] pads = {{1, 2}, {2, 1}};
        long[] zShape = {6, 7};
        double[] x = values(xShape, (k, c) -> 1 + k);
        run(() -> forEachDevice(device -> {
            for (DataType type : admitted(device, NUMERIC)) {
                for (Layout layout : Layout.values()) {
                    String name = "device " + device + ", " + type + ", " + layout;
                    check(name + ", CONSTANT 9 from a T argument", () -> {
                        Placed z = output(type, zShape, layout);
                        custom("pad", arrays(place(type, xShape, x, layout).array, paddings(pads)), arrays(z.array),
                                new long[]{0}, new double[]{9}, NO_B);
                        assertPlaced("z", z, padded(x, xShape, pads, 0, 9), EXACT);
                    });
                    check(name + ", CONSTANT -3 from a value input", () -> {
                        Placed z = output(type, zShape, layout);
                        custom("pad", arrays(place(type, xShape, x, layout).array, paddings(pads),
                                Nd4j.scalar(type, -3.0)), arrays(z.array), new long[]{0}, NO_T, NO_B);
                        assertPlaced("z", z, padded(x, xShape, pads, 0, -3), EXACT);
                    });
                    check(name + ", REFLECT", () -> {
                        Placed z = output(type, zShape, layout);
                        custom("pad", arrays(place(type, xShape, x, layout).array, paddings(pads)), arrays(z.array),
                                new long[]{1}, NO_T, NO_B);
                        assertPlaced("z", z, padded(x, xShape, pads, 1, 0), EXACT);
                    });
                    check(name + ", SYMMETRIC", () -> {
                        Placed z = output(type, zShape, layout);
                        custom("pad", arrays(place(type, xShape, x, layout).array, paddings(pads)), arrays(z.array),
                                new long[]{2}, NO_T, NO_B);
                        assertPlaced("z", z, padded(x, xShape, pads, 2, 0), EXACT);
                    });
                }
                check("device " + device + ", " + type + ", CONSTANT padding of an empty [0, 3] input", () -> {
                    long[][] emptyPads = {{1, 1}, {0, 0}};
                    INDArray z = Nd4j.create(type, 2, 3);
                    custom("pad", arrays(Nd4j.create(type, 0, 3), paddings(emptyPads)), arrays(z),
                            new long[]{0}, new double[]{9}, NO_B);
                    assertValues("z", z, constant(6, 9), EXACT);
                });
            }
        }));
    }

    /** mirror_pad: I argument 0 is REFLECT, anything else SYMMETRIC (mirrorPad.cpp). */
    @Test
    void mirrorPadMatchesReflectAndSymmetric() {
        long[] xShape = {3, 4};
        long[][] pads = {{1, 2}, {2, 1}};
        long[] zShape = {6, 7};
        double[] x = values(xShape, (k, c) -> 1 + k);
        run(() -> forEachDevice(device -> {
            for (DataType type : admitted(device, FLOATS)) {
                for (Layout layout : Layout.values()) {
                    for (int mode = 0; mode < 2; mode++) {
                        int m = mode;
                        check("device " + device + ", " + type + ", " + layout + (m == 0 ? ", REFLECT" : ", SYMMETRIC"),
                                () -> {
                                    Placed z = output(type, zShape, layout);
                                    custom("mirror_pad", arrays(place(type, xShape, x, layout).array, paddings(pads)),
                                            arrays(z.array), new long[]{m}, NO_T, NO_B);
                                    assertPlaced("z", z, padded(x, xShape, pads, m == 0 ? 1 : 2, 0), EXACT);
                                });
                    }
                }
            }
        }));
    }

    // ── fill / sequence_mask / in_top_k ────────────────────────────────────────────────────────────────────────────

    /** fill.cpp: a value input, else T_ARG(0) (truncated by an integer output's assign), else I_ARG(0). */
    @Test
    void fillTakesItsValueFromEachSource() {
        long[] shape = {2, 3};
        run(() -> forEachDevice(device -> {
            for (DataType type : admitted(device, NUMERIC)) {
                boolean integer = type == DataType.INT || type == DataType.LONG;
                for (Layout layout : Layout.values()) {
                    String name = "device " + device + ", " + type + ", " + layout;
                    check(name + ", value input 5", () -> {
                        Placed z = output(type, shape, layout);
                        custom("fill", arrays(Nd4j.createFromArray(2, 3), Nd4j.scalar(type, 5.0)), arrays(z.array),
                                NO_I, NO_T, NO_B);
                        assertPlaced("z", z, constant(6, 5), EXACT);
                    });
                    check(name + ", T argument 2.5", () -> {
                        Placed z = output(type, shape, layout);
                        custom("fill", arrays(Nd4j.createFromArray(2, 3)), arrays(z.array), NO_I,
                                new double[]{2.5}, NO_B);
                        assertPlaced("z", z, constant(6, integer ? 2 : 2.5), EXACT);
                    });
                    check(name + ", I argument 7", () -> {
                        Placed z = output(type, shape, layout);
                        custom("fill", arrays(Nd4j.createFromArray(2, 3)), arrays(z.array), new long[]{7}, NO_T,
                                NO_B);
                        assertPlaced("z", z, constant(6, 7), EXACT);
                    });
                }
            }
        }));
    }

    /** sequence_mask: z[..., j] = j < lengths[...], for rank-1 and rank-2 lengths and several output dtypes. */
    @Test
    void sequenceMaskMarksPositionsBelowEachLength() {
        long[][] lengthShapes = {{4}, {2, 2}};
        double[][] lengthValues = {{0, 2, 5, 3}, {1, 4, 0, 6}};
        int maxLength = 6;
        DataType[] outputTypes = {DataType.BOOL, DataType.INT, DataType.FLOAT, DataType.HALF};
        run(() -> forEachDevice(device -> {
            for (int s = 0; s < lengthShapes.length; s++) {
                long[] lengthShape = lengthShapes[s];
                double[] lengths = lengthValues[s];
                long[] zShape = Arrays.copyOf(lengthShape, lengthShape.length + 1);
                zShape[lengthShape.length] = maxLength;
                double[] expected = values(zShape, (k, c) -> c[c.length - 1] < lengths[k / maxLength] ? 1 : 0);
                for (DataType lengthType : INTEGERS) {
                    for (DataType type : outputTypes) {
                        for (Layout layout : Layout.values()) {
                            check("device " + device + ", lengths " + Arrays.toString(lengthShape) + " " + lengthType
                                    + ", output " + type + ", " + layout, () -> {
                                Placed z = output(type, zShape, layout);
                                custom("sequence_mask", arrays(place(lengthType, lengthShape, lengths, layout).array),
                                        arrays(z.array), new long[]{maxLength}, NO_T, NO_B);
                                assertPlaced("mask", z, expected, EXACT);
                            });
                        }
                    }
                }
            }
        }));
    }

    /**
     * in_top_k (helpers top_k inTopK) uses the top_k ranking: the target class is in the top k iff fewer than k
     * columns rank before it, where column c ranks before the target t when p[c] > p[t], or p[c] == p[t] and c < t.
     * Every row has a tie, the target sits on either side of it, and a target outside [0, width) is never in the top
     * k.
     */
    @Test
    void inTopKRanksTiesByLowerIndexLikeTopK() {
        long[] shape = {4, 5};
        // Rows: {0,1.5,1,0.5,0}, {1.5,1,0.5,0,1.5}, {1,0.5,0,1.5,1}, {0.5,0,1.5,1,0.5}.
        double[] predictions = values(shape, (k, c) -> (k * 3 % 4) / 2.0);
        double[] targets = {4, 0, 4, 5};
        long[] ks = {1, 2, 3, 5};
        run(() -> forEachDevice(device -> {
            for (DataType type : admitted(device, FLOATS)) {
                for (Layout layout : Layout.values()) {
                    for (long k : ks) {
                        double[] expected = new double[4];
                        for (int r = 0; r < 4; r++) {
                            int t = (int) targets[r];
                            if (t < 0 || t >= 5) {
                                expected[r] = 0;
                                continue;
                            }
                            double target = predictions[r * 5 + t];
                            int before = 0;
                            for (int c = 0; c < 5; c++) {
                                double p = predictions[r * 5 + c];
                                before += p > target || (p == target && c < t) ? 1 : 0;
                            }
                            expected[r] = before < k ? 1 : 0;
                        }
                        check("device " + device + ", " + type + ", " + layout + ", k " + k, () -> {
                            Placed z = output(DataType.BOOL, new long[]{4}, layout);
                            custom("in_top_k", arrays(place(type, shape, predictions, layout).array,
                                    place(DataType.INT, new long[]{4}, targets, layout).array), arrays(z.array),
                                    new long[]{k}, NO_T, NO_B);
                            assertPlaced("in top k", z, expected, EXACT);
                        });
                    }
                }
            }
        }));
    }

    // ── Bitwise (generic/bitwise; ops.h ShiftLeft/ShiftRight/IntAnd/IntOr/IntXor/CyclicShiftLeft/Right) ──────────

    /**
     * shift_bits, rshift_bits (arithmetic), bitwise_and/or/xor and the cyclic shifts, elementwise and against a
     * scalar. The cyclic shifts take nonnegative values and shifts in [1, 8], where sd_rotl/sd_rotr equal Java's
     * rotations.
     */
    @Test
    void bitwiseOpsMatchJavaIntegerArithmetic() {
        long[] shape = {2, 4};
        double[] signed = {-37, -1, 0, 5, 1000, 77, -1024, 12345};
        double[] nonNegative = {0, 1, 5, 1000, 77, 12345, 65535, 3};
        double[] shifts = {0, 1, 2, 3, 4, 5, 6, 7};
        double[] rotations = {1, 2, 3, 4, 5, 6, 7, 8};
        double[] masks = {3, -2, 255, 6, 1023, 0, -1, 99};
        String[] names = {"shift_bits", "rshift_bits", "bitwise_and", "bitwise_or", "bitwise_xor",
                "cyclic_shift_bits", "cyclic_rshift_bits"};
        double[][] xs = {signed, signed, signed, signed, signed, nonNegative, nonNegative};
        double[][] ys = {shifts, shifts, masks, masks, masks, rotations, rotations};
        double[] scalars = {3, 3, 6, 6, 6, 3, 3};
        run(() -> forEachDevice(device -> {
            for (DataType type : INTEGERS) {
                boolean wide = type == DataType.LONG;
                for (int o = 0; o < names.length; o++) {
                    String op = names[o];
                    double[] x = xs[o];
                    double[] y = ys[o];
                    long scalar = (long) scalars[o];
                    long[] elementwise = new long[x.length];
                    long[] withScalar = new long[x.length];
                    for (int i = 0; i < x.length; i++) {
                        elementwise[i] = bitwise(op, wide, (long) x[i], (long) y[i]);
                        withScalar[i] = bitwise(op, wide, (long) x[i], scalar);
                    }
                    for (Layout layout : Layout.values()) {
                        String name = "device " + device + ", " + type + ", " + op + ", " + layout;
                        check(name + ", elementwise", () -> {
                            Placed z = output(type, shape, layout);
                            custom(op, arrays(place(type, shape, x, layout).array, place(type, shape, y, layout).array),
                                    arrays(z.array), NO_I, NO_T, NO_B);
                            assertLongs("z", z, elementwise);
                        });
                        check(name + ", scalar " + scalar, () -> {
                            Placed z = output(type, shape, layout);
                            custom(op, arrays(place(type, shape, x, layout).array, Nd4j.scalar(type, (double) scalar)),
                                    arrays(z.array), NO_I, NO_T, NO_B);
                            assertLongs("z", z, withScalar);
                        });
                    }
                }
                for (Layout layout : Layout.values()) {
                    long[] toggled = new long[signed.length];
                    for (int i = 0; i < signed.length; i++) {
                        toggled[i] = wide ? ~(long) signed[i] : ~(int) signed[i];
                    }
                    check("device " + device + ", " + type + ", toggle_bits, " + layout, () -> {
                        Placed z = output(type, shape, layout);
                        custom("toggle_bits", arrays(place(type, shape, signed, layout).array), arrays(z.array),
                                NO_I, NO_T, NO_B);
                        assertLongs("z", z, toggled);
                    });
                }
            }
        }));
    }

    // ── scatter_nd_update (generic/transforms/scatter_nd_update.cpp; helpers scatterND with CopyPws) ──────────────

    /**
     * Rows (index depth 1) and single elements (depth 2) are replaced, a repeated index keeps its last update, the
     * update works in place and into a separate output, and empty indices make the output equal to the input.
     */
    @Test
    void scatterNdUpdateKeepsTheLastUpdatePerIndex() {
        long[] shape = {4, 3};
        double[] input = values(shape, (k, c) -> 1 + k);
        double[][] rowIndices = {{1}, {3}, {1}};
        double[] rowUpdates = values(new long[]{3, 3}, (k, c) -> -(10 + k));
        double[] rowsExpected = input.clone();
        for (int u = 0; u < rowIndices.length; u++) {
            int row = (int) rowIndices[u][0];
            for (int c = 0; c < 3; c++) {
                rowsExpected[row * 3 + c] = rowUpdates[u * 3 + c];
            }
        }
        double[][] cellIndices = {{0, 1}, {2, 2}, {0, 1}};
        double[] cellUpdates = {50, 60, 70};
        double[] cellsExpected = input.clone();
        for (int u = 0; u < cellIndices.length; u++) {
            cellsExpected[(int) cellIndices[u][0] * 3 + (int) cellIndices[u][1]] = cellUpdates[u];
        }
        run(() -> forEachDevice(device -> {
            for (DataType type : admitted(device, NUMERIC)) {
                for (Layout layout : Layout.values()) {
                    String name = "device " + device + ", " + type + ", " + layout;
                    for (boolean inPlace : new boolean[]{false, true}) {
                        String where = inPlace ? " in place" : " into a separate output";
                        check(name + ", rows" + where, () -> {
                            Placed in = place(type, shape, input, layout);
                            Placed z = inPlace ? in : output(type, shape, layout);
                            custom("scatter_nd_update", arrays(in.array, intMatrix(rowIndices),
                                    place(type, new long[]{3, 3}, rowUpdates, layout).array), arrays(z.array),
                                    NO_I, NO_T, NO_B);
                            assertPlaced("z", z, rowsExpected, EXACT);
                        });
                        check(name + ", cells" + where, () -> {
                            Placed in = place(type, shape, input, layout);
                            Placed z = inPlace ? in : output(type, shape, layout);
                            custom("scatter_nd_update", arrays(in.array, intMatrix(cellIndices),
                                    place(type, new long[]{3}, cellUpdates, layout).array), arrays(z.array),
                                    NO_I, NO_T, NO_B);
                            assertPlaced("z", z, cellsExpected, EXACT);
                        });
                    }
                    check(name + ", empty indices copy the input", () -> {
                        Placed z = output(type, shape, layout);
                        custom("scatter_nd_update", arrays(place(type, shape, input, layout).array,
                                Nd4j.create(DataType.INT, 0, 1), Nd4j.create(type, 0, 3)), arrays(z.array),
                                NO_I, NO_T, NO_B);
                        assertPlaced("z", z, input, EXACT);
                    });
                }
            }
        }));
    }

    // ── scatter_nd_add / scatter_nd_sub (generic/transforms; helpers scatterND with Add/Subtract; Vulkan key sort +
    //    row-ordered AccT fold stages) ──────────────────────────────────────────────────────────────────────────

    /**
     * Rows are sorted by (target, row) and each target folds its rows in ascending row order from +0 before adding
     * the input once, so a repeated row accumulates all of its updates deterministically; rows outside the output
     * are skipped; the op works in place and into a separate output; empty indices make the output equal to
     * the input. Rows (depth 1) and single elements (depth 2) are both covered.
     */
    @Test
    void scatterNdAddAndSubAccumulateDuplicateIndices() {
        long[] shape = {4, 3};
        double[] input = values(shape, (k, c) -> 1 + k);
        double[][] rowIndices = {{1}, {3}, {1}, {7}, {1}};
        double[] rowUpdates = values(new long[]{5, 3}, (k, c) -> k % 4 - 1);
        double[][] cellIndices = {{0, 1}, {2, 2}, {0, 1}, {4, 0}};
        double[] cellUpdates = {5, 6, 7, 9};
        run(() -> forEachDevice(device -> {
            for (String op : new String[]{"scatter_nd_add", "scatter_nd_sub"}) {
                double sign = op.equals("scatter_nd_sub") ? -1 : 1;
                double[] rowsExpected = input.clone();
                for (int u = 0; u < rowIndices.length; u++) {
                    int row = (int) rowIndices[u][0];
                    if (row >= shape[0]) {
                        continue;
                    }
                    for (int c = 0; c < 3; c++) {
                        rowsExpected[row * 3 + c] += sign * rowUpdates[u * 3 + c];
                    }
                }
                double[] cellsExpected = input.clone();
                for (int u = 0; u < cellIndices.length; u++) {
                    int row = (int) cellIndices[u][0];
                    int column = (int) cellIndices[u][1];
                    if (row >= shape[0] || column >= shape[1]) {
                        continue;
                    }
                    cellsExpected[row * 3 + column] += sign * cellUpdates[u];
                }
                for (DataType type : admitted(device, NUMERIC)) {
                    for (Layout layout : Layout.values()) {
                        String name = "device " + device + ", " + op + ", " + type + ", " + layout;
                        for (boolean inPlace : new boolean[]{false, true}) {
                            String where = inPlace ? " in place" : " into a separate output";
                            check(name + ", rows" + where, () -> {
                                Placed in = place(type, shape, input, layout);
                                Placed z = inPlace ? in : output(type, shape, layout);
                                custom(op, arrays(in.array, intMatrix(rowIndices),
                                        place(type, new long[]{5, 3}, rowUpdates, layout).array), arrays(z.array),
                                        NO_I, NO_T, NO_B);
                                assertPlaced("z", z, rowsExpected, EXACT);
                            });
                            check(name + ", cells" + where, () -> {
                                Placed in = place(type, shape, input, layout);
                                Placed z = inPlace ? in : output(type, shape, layout);
                                custom(op, arrays(in.array, intMatrix(cellIndices),
                                        place(type, new long[]{4}, cellUpdates, layout).array), arrays(z.array),
                                        NO_I, NO_T, NO_B);
                                assertPlaced("z", z, cellsExpected, EXACT);
                            });
                        }
                        check(name + ", empty indices copy the input", () -> {
                            Placed z = output(type, shape, layout);
                            custom(op, arrays(place(type, shape, input, layout).array,
                                    Nd4j.create(DataType.INT, 0, 1), Nd4j.create(type, 0, 3)), arrays(z.array),
                                    NO_I, NO_T, NO_B);
                            assertPlaced("z", z, input, EXACT);
                        });
                    }
                }
            }
        }));
    }

    // ── scatter_nd with scalar slices (helpers scatterND; Vulkan zero seed + key sort + row-ordered AccT fold) ────

    /**
     * Scalar slices with many more index rows than output elements: every element receives the sum of its rows in
     * row order and elements no row names stay zero.
     */
    @Test
    void scatterNdScalarSlicesSumManyRowsPerElement() {
        int rows = 48;
        int targets = 7;
        double[][] indices = new double[rows][1];
        for (int r = 0; r < rows; r++) {
            // Element 6 is never named.
            indices[r][0] = (r * 5) % 6;
        }
        double[] updates = values(new long[]{rows}, (k, c) -> (k % 5) - 2);
        double[] expected = new double[targets];
        for (int r = 0; r < rows; r++) {
            expected[(int) indices[r][0]] += updates[r];
        }
        run(() -> forEachDevice(device -> {
            for (DataType type : admitted(device, NUMERIC)) {
                for (Layout layout : Layout.values()) {
                    check("device " + device + ", " + type + ", " + layout, () -> {
                        Placed z = output(type, new long[]{targets}, layout);
                        custom("scatter_nd", arrays(intMatrix(indices),
                                place(type, new long[]{rows}, updates, layout).array,
                                Nd4j.createFromArray((long) targets)), arrays(z.array), NO_I, NO_T, NO_B);
                        assertPlaced("z", z, expected, EXACT);
                    });
                }
            }
        }));
    }

    /**
     * Inexact fractional updates over 4096 rows into 8 targets (two rows out of range): scatter_nd, scatter_nd_add
     * and scatter_nd_sub must equal the row-order fold from +0 in the element type followed by one add of the seed,
     * bit for bit, on every repeat - the order a parallel or atomic reduction would not reproduce.
     */
    @Test
    void scatterNdFamilyFoldsInexactRowsBitExactlyInRowOrder() {
        int rows = 4096;
        int targets = 8;
        double[][] indices = new double[rows][1];
        for (int r = 0; r < rows; r++) {
            indices[r][0] = r == 1500 ? targets : r == 2900 ? -1 : Math.floorMod(r * 5 + r / 3, targets);
        }
        double[] updates = values(new long[]{rows}, (k, c) -> (float) ((Math.floorMod(k * 7919, 1999) - 999) * 1.0e-3));
        double[] seed = values(new long[]{targets}, (k, c) -> (float) (0.37 * k - 1.1));
        run(() -> forEachDevice(device -> {
            for (DataType type : admitted(device, DataType.FLOAT, DataType.DOUBLE)) {
                boolean wide = type == DataType.DOUBLE;
                for (String op : new String[]{"scatter_nd", "scatter_nd_add", "scatter_nd_sub"}) {
                    boolean subtract = op.equals("scatter_nd_sub");
                    double[] base = op.equals("scatter_nd") ? new double[targets] : seed;
                    double[] acc = new double[targets];
                    float[] accFloat = new float[targets];
                    boolean[] touched = new boolean[targets];
                    for (int r = 0; r < rows; r++) {
                        int t = (int) indices[r][0];
                        if (t < 0 || t >= targets) {
                            continue;
                        }
                        touched[t] = true;
                        acc[t] = subtract ? acc[t] - updates[r] : acc[t] + updates[r];
                        accFloat[t] = subtract ? accFloat[t] - (float) updates[r] : accFloat[t] + (float) updates[r];
                    }
                    double[] expected = base.clone();
                    for (int t = 0; t < targets; t++) {
                        if (touched[t]) {
                            expected[t] = wide ? base[t] + acc[t] : (double) ((float) base[t] + accFloat[t]);
                        }
                    }
                    for (Layout layout : Layout.values()) {
                        for (int repeat = 0; repeat < 3; repeat++) {
                            check("device " + device + ", " + op + ", " + type + ", " + layout + ", repeat " + repeat,
                                    () -> {
                                Placed z = output(type, new long[]{targets}, layout);
                                INDArray updatesArray = place(type, new long[]{rows}, updates, layout).array;
                                INDArray[] inputs = op.equals("scatter_nd")
                                        ? arrays(intMatrix(indices), updatesArray, Nd4j.createFromArray((long) targets))
                                        : arrays(place(type, new long[]{targets}, seed, layout).array,
                                                intMatrix(indices), updatesArray);
                                custom(op, inputs, arrays(z.array), NO_I, NO_T, NO_B);
                                assertPlaced("z", z, expected, EXACT);
                            });
                        }
                    }
                }
            }
        }));
    }

    // ── scatter_add / _sub / _mul / _div / _max / _min / _upd (generic/transforms; helpers scatter; Vulkan key sort +
    //    row-ordered chain) ──────────────────────────────────────────────────────────────────────────────────────

    private static final String[] SCATTER_OPS =
            {"scatter_add", "scatter_sub", "scatter_mul", "scatter_div", "scatter_max", "scatter_min", "scatter_upd"};

    /**
     * One step z = z op u of the non-ND scatter chain (and of scatter_update's op codes), on values whose results
     * are exact in every tested dtype; integer division truncates. Max/min are MaxPairwise/MinPairwise:
     * z > u ? z : u, so a NaN on either side yields u.
     */
    private static double scatterStep(String op, boolean integer, double z, double u) {
        switch (op) {
            case "scatter_add": case "add": return z + u;
            case "scatter_sub": case "sub": return z - u;
            case "scatter_mul": case "mul": return z * u;
            case "scatter_div": case "div": return integer ? (double) ((long) z / (long) u) : z / u;
            case "rsub": return u - z;
            case "rdiv": return integer ? (double) ((long) u / (long) z) : u / z;
            case "scatter_max": return z > u ? z : u;
            case "scatter_min": return z < u ? z : u;
            case "scatter_upd": case "assign": return u;
            default: throw new IllegalArgumentException(op);
        }
    }

    /** The row-order chain onto {@code seed}; rows whose target is outside [0, targets) are skipped. */
    private static double[] scatterChain(String op, boolean integer, double[] seed, int[] rowTargets,
                                         double[] updates, int slice) {
        double[] z = seed.clone();
        int targets = seed.length / slice;
        for (int u = 0; u < rowTargets.length; u++) {
            int target = rowTargets[u];
            if (target < 0 || target >= targets) {
                continue;
            }
            for (int s = 0; s < slice; s++) {
                z[target * slice + s] = scatterStep(op, integer, z[target * slice + s], updates[u * slice + s]);
            }
        }
        return z;
    }

    /**
     * Index i names z's dim-0 row; rows sharing an index apply in ascending row order with one rounding per step
     * (scatter_add / scatter_sub fold them in AccT and round once, which equals the chain on these exact values);
     * the row naming 6 (outside [0, 4)) is skipped; the op works in place and into a separate output without
     * touching its input; empty indices make the output equal to the input. Seeds 1..12 and updates in {1, 2} keep
     * every chain exact in every dtype (division by 1 or 2 only).
     */
    @Test
    void scatterFamilyAppliesDuplicateRowsInRowOrder() {
        long[] shape = {4, 3};
        int[] rowTargets = {1, 3, 1, 0, 6, 1};
        double[] input = values(shape, (k, c) -> 1 + k);
        double[] updates = values(new long[]{rowTargets.length, 3}, (k, c) -> 1 + Math.floorMod(k * 5, 2));
        run(() -> forEachDevice(device -> {
            for (String op : SCATTER_OPS) {
                for (DataType type : admitted(device, NUMERIC)) {
                    boolean integer = type == DataType.INT || type == DataType.LONG;
                    double[] expected = scatterChain(op, integer, input, rowTargets, updates, 3);
                    // Integer steps and every float step but division are exact; Vulkan's OpFDiv is 2.5 ULP.
                    double tol = op.equals("scatter_div") && !integer ? tolerance(type) : EXACT;
                    for (Layout layout : Layout.values()) {
                        String name = "device " + device + ", " + op + ", " + type + ", " + layout;
                        for (boolean inPlace : new boolean[]{false, true}) {
                            check(name + (inPlace ? ", in place" : ", into a separate output"), () -> {
                                Placed in = place(type, shape, input, layout);
                                Placed z = inPlace ? in : output(type, shape, layout);
                                custom(op, arrays(in.array, Nd4j.createFromArray(rowTargets),
                                        place(type, new long[]{rowTargets.length, 3}, updates, layout).array),
                                        arrays(z.array), NO_I, NO_T, NO_B);
                                assertPlaced("z", z, expected, tol);
                                if (!inPlace) {
                                    assertPlaced("input", in, input, EXACT);
                                }
                            });
                        }
                        check(name + ", empty indices copy the input", () -> {
                            Placed z = output(type, shape, layout);
                            custom(op, arrays(place(type, shape, input, layout).array,
                                    Nd4j.create(DataType.INT, 0), Nd4j.create(type, 0, 3)), arrays(z.array),
                                    NO_I, NO_T, NO_B);
                            assertPlaced("z", z, input, EXACT);
                        });
                    }
                }
            }
        }));
    }

    /**
     * Repeated destinations accumulate in AccT (the wider aggregate type -- FLOAT for a HALF or BFLOAT16
     * destination, per simdOps::AggregateType) from +0, add the seed once, and round to storage ONCE --
     * never a per-step storage-typed chain. scatter.cpp's own comment gives the canonical witness: a HALF
     * destination receiving 2048 + 1 + 1 lands on 2050 (fold the group in AccT, then one HALF rounding of
     * 2050, which is exact), never 2048 (what round(round(2048 + 1)) + 1) would give, since 2049 ties to
     * even at 2048 under HALF's ULP-2 grid at this magnitude -- "not the 2048 a per-step storage-typed
     * accumulation would give", in the helper's own words. Subtract mirrors it by sign: -2048 - 1 - 1 folds
     * to -2050 in AccT, never the -2048 a per-step chain would give for the same tie-to-even reason.
     * VulkanOpLowerings.cpp's generalScatterCombine documents the identical contract for scatter_add /
     * scatter_sub ("(Y)((AccT)seed + fold) with fold = +0 -/+ every row of the group in AccT"), gated on
     * the group having more than one row (a lone contribution applies generalScatterStep directly, which
     * both models agree on -- row 1 below is that baseline). scatterFamilyAppliesDuplicateRowsInRowOrder
     * above cannot tell the two models apart because every value there is exact in every tested dtype
     * (seeds 1..12, updates in {1, 2}); this test's magnitudes are chosen so the two models provably
     * disagree in HALF (FLOAT/DOUBLE never lose precision here, and BFLOAT16's coarser ULP-16 grid at this
     * magnitude happens to agree under both models, so HALF alone is the discriminating case, exactly as
     * the CPU helper's own example uses it).
     */
    @Test
    void scatterAddSubAccumulatesInAccTRoundOnceNotPerStepChain() {
        long[] shape = {3, 2};
        int cols = (int) shape[1];
        int[] rowTargets = {0, 1, 0};
        run(() -> forEachDevice(device -> {
            for (String op : new String[]{"scatter_add", "scatter_sub"}) {
                boolean subtract = op.equals("scatter_sub");
                // Subtract mirrors the Add boundary by sign (-2048 instead of 2048) so the same +1, +1
                // duplicate contributions push the destination's magnitude further into the coarse ULP-2
                // grid for both ops, rather than back down into the exact ULP-1 grid below 2048.
                double boundary = subtract ? -2048 : 2048;
                double[] input = {boundary, boundary, 5, 5, 4, 4};
                double[] updates = {1, 1, 10, 10, 1, 1};
                for (DataType type : admitted(device, FLOATS)) {
                    double[] expected = new double[(int) shape[0] * cols];
                    for (int col = 0; col < cols; col++) {
                        // Row 0 (rowTargets[0] == rowTargets[2] == 0): the seed and both duplicate rows
                        // (updates[col], updates[4 + col]) fold in double -- exact at these magnitudes --
                        // then round to the storage dtype ONCE, mirroring the device's AccT contract.
                        double row0 = roundTrip(type, subtract
                                ? boundary - updates[col] - updates[4 + col]
                                : boundary + updates[col] + updates[4 + col]);
                        // Row 1 (rowTargets[1] == 1): a single contribution, no duplicate to fold -- the
                        // per-step and AccT-accumulate models agree trivially, the baseline both share.
                        double row1 = roundTrip(type, subtract ? 5 - updates[2 + col] : 5 + updates[2 + col]);
                        expected[col] = row0;
                        expected[cols + col] = row1;
                        expected[2 * cols + col] = 4; // row 2 is never named; passes through unchanged.
                    }
                    for (Layout layout : Layout.values()) {
                        check("device " + device + ", " + op + ", " + type + ", " + layout, () -> {
                            Placed z = output(type, shape, layout);
                            custom(op, arrays(place(type, shape, input, layout).array,
                                    Nd4j.createFromArray(rowTargets),
                                    place(type, new long[]{rowTargets.length, shape[1]}, updates, layout).array),
                                    arrays(z.array), NO_I, NO_T, NO_B);
                            assertPlaced("z", z, expected, EXACT);
                        });
                    }
                }
            }
        }));
    }

    /** scatter_max / scatter_min with NaN in the input and in update rows: the pairwise select yields the row. */
    @Test
    void scatterMaxMinFollowThePairwiseSelectOnNaN() {
        long[] shape = {2, 3};
        int[] rowTargets = {1, 1, 0, 1};
        double nan = Double.NaN;
        double[] input = {0.5, nan, -2, 3, 1, nan};
        double[] updates = {1, 2, nan, nan, -1, 4, -3, nan, 0.25, 2.5, -0.5, 7};
        run(() -> forEachDevice(device -> {
            for (String op : new String[]{"scatter_max", "scatter_min"}) {
                double[] expected = scatterChain(op, false, input, rowTargets, updates, 3);
                for (DataType type : admitted(device, FLOATS)) {
                    for (Layout layout : Layout.values()) {
                        check("device " + device + ", " + op + ", " + type + ", " + layout, () -> {
                            Placed z = output(type, shape, layout);
                            custom(op, arrays(place(type, shape, input, layout).array,
                                    Nd4j.createFromArray(rowTargets),
                                    place(type, new long[]{rowTargets.length, 3}, updates, layout).array),
                                    arrays(z.array), NO_I, NO_T, NO_B);
                            assertPlaced("z", z, expected, EXACT);
                        });
                    }
                }
            }
        }));
    }

    // ── scatter_update (generic/transforms/scatter_update.cpp; helpers scatterUpdate; Vulkan copy + TAD rows) ────

    private static final String[] SCATTER_UPDATE_OPS = {"add", "sub", "mul", "div", "rsub", "rdiv", "assign"};

    /** IArgs of scatter_update over row sub-arrays (TAD dimension 1): op code, 1, 1, count, indices. */
    private static long[] scatterUpdateArgs(int opCode, int[] indices) {
        long[] iArgs = new long[4 + indices.length];
        iArgs[0] = opCode;
        iArgs[1] = 1;
        iArgs[2] = 1;
        iArgs[3] = indices.length;
        for (int i = 0; i < indices.length; i++) {
            iArgs[4 + i] = indices[i];
        }
        return iArgs;
    }

    /**
     * Every op code applies duplicate indices in index order onto a copy of the operand (never the operand itself
     * out of place); an unknown op code leaves the copy; BOOL assigns. Integer rdiv is skipped: a chain reaching
     * zero would divide by it (undefined in C++).
     */
    @Test
    void scatterUpdateAppliesEveryOpCodeInIndexOrder() {
        long[] shape = {4, 3};
        int[] indices = {1, 3, 1, 0, 1};
        double[] input = values(shape, (k, c) -> 1 + k);
        double[] updates = values(new long[]{indices.length, 3}, (k, c) -> 1 + Math.floorMod(k * 3, 2));
        run(() -> forEachDevice(device -> {
            for (DataType type : admitted(device, NUMERIC)) {
                boolean integer = type == DataType.INT || type == DataType.LONG;
                for (int opCode = 0; opCode < SCATTER_UPDATE_OPS.length; opCode++) {
                    String op = SCATTER_UPDATE_OPS[opCode];
                    if (integer && op.equals("rdiv")) {
                        continue;
                    }
                    double[] expected = scatterChain(op, integer, input, indices, updates, 3);
                    double tol = op.endsWith("div") && !integer ? tolerance(type) : EXACT;
                    long[] iArgs = scatterUpdateArgs(opCode, indices);
                    for (Layout layout : Layout.values()) {
                        String name = "device " + device + ", " + op + ", " + type + ", " + layout;
                        check(name, () -> {
                            Placed in = place(type, shape, input, layout);
                            Placed z = output(type, shape, layout);
                            custom("scatter_update", arrays(in.array,
                                    place(type, new long[]{indices.length, 3}, updates, layout).array),
                                    arrays(z.array), iArgs, NO_T, NO_B);
                            assertPlaced("z", z, expected, tol);
                            assertPlaced("operand", in, input, EXACT);
                        });
                    }
                }
                check("device " + device + ", " + type + ", unknown op code keeps the operand", () -> {
                    Placed z = output(type, shape, Layout.CONTIGUOUS);
                    custom("scatter_update", arrays(place(type, shape, input, Layout.CONTIGUOUS).array,
                            place(type, new long[]{indices.length, 3}, updates, Layout.CONTIGUOUS).array),
                            arrays(z.array), scatterUpdateArgs(9, indices), NO_T, NO_B);
                    assertPlaced("z", z, input, EXACT);
                });
            }
            check("device " + device + ", BOOL assign keeps the last row per index", () -> {
                double[] boolInput = values(shape, (k, c) -> k % 2);
                double[] boolUpdates = values(new long[]{indices.length, 3}, (k, c) -> (k / 2) % 2);
                double[] expected = scatterChain("assign", true, boolInput, indices, boolUpdates, 3);
                Placed z = output(DataType.BOOL, shape, Layout.CONTIGUOUS);
                custom("scatter_update", arrays(place(DataType.BOOL, shape, boolInput, Layout.CONTIGUOUS).array,
                        place(DataType.BOOL, new long[]{indices.length, 3}, boolUpdates, Layout.CONTIGUOUS).array),
                        arrays(z.array), scatterUpdateArgs(6, indices), NO_T, NO_B);
                assertPlaced("z", z, expected, EXACT);
            });
        }));
    }

    // ── checkIndices and dtype admission ───────────────────────────────────────────────────────────────────────

    /**
     * checkIndices = B_ARG(1): out-of-range index ELEMENTS are counted on the device and the op fails with its own
     * message (CUDA's host readback of helpers::checkIndices); valid indices still succeed afterwards.
     */
    @Test
    void scatterCheckIndicesRaisesTheOpError() {
        long[] shape = {4, 3};
        double[] input = values(shape, (k, c) -> 1 + k);
        run(() -> forEachDevice(device -> {
            check("device " + device + ", scatter_nd_add", () -> {
                // Row 1 has both coordinates out of range: two wrong elements.
                double[][] bad = {{0, 1}, {5, 9}, {2, 2}};
                INDArray z = output(DataType.FLOAT, shape, Layout.CONTIGUOUS).array;
                Throwable thrown = assertThrows(Throwable.class, () -> custom("scatter_nd_add",
                        arrays(place(DataType.FLOAT, shape, input, Layout.CONTIGUOUS).array, intMatrix(bad),
                                Nd4j.createFromArray(1f, 2f, 3f)), arrays(z), NO_I, NO_T, new boolean[]{false, true}));
                assertErrorText(thrown,
                        "SCATTER_ND_ADD OP: please check elements of indices-array, total number of wrong elements is 2!");
                clearLastErrorOnEveryDevice();
                double[][] good = {{0, 1}, {3, 2}, {0, 1}};
                double[] expected = input.clone();
                expected[1] += 1 + 3;
                expected[11] += 2;
                Placed ok = output(DataType.FLOAT, shape, Layout.CONTIGUOUS);
                custom("scatter_nd_add", arrays(place(DataType.FLOAT, shape, input, Layout.CONTIGUOUS).array,
                        intMatrix(good), Nd4j.createFromArray(1f, 2f, 3f)), arrays(ok.array), NO_I, NO_T,
                        new boolean[]{false, true});
                assertPlaced("z", ok, expected, EXACT);
            });
            check("device " + device + ", scatter_add", () -> {
                INDArray z = output(DataType.FLOAT, shape, Layout.CONTIGUOUS).array;
                Throwable thrown = assertThrows(Throwable.class, () -> custom("scatter_add",
                        arrays(place(DataType.FLOAT, shape, input, Layout.CONTIGUOUS).array,
                                Nd4j.createFromArray(1, 4, -1),
                                Nd4j.create(DataType.FLOAT, 3, 3)), arrays(z), NO_I, NO_T, new boolean[]{false, true}));
                assertErrorText(thrown,
                        "SCATTER_ADD OP: please check elements of indices-array, total number of wrong elements is 2!");
                clearLastErrorOnEveryDevice();
            });
        }));
    }

    /** Every scatter / scatter_nd op declares {ALL_INTS, ALL_FLOATS}: BOOL is rejected, as on CPU and CUDA. */
    @Test
    void scatterNdAddRejectsBool() {
        run(() -> forEachDevice(device -> check("device " + device, () -> {
            INDArray ref = Nd4j.createFromArray(true, false, true);
            INDArray z = Nd4j.create(DataType.BOOL, 3);
            assertThrows(Throwable.class, () -> custom("scatter_nd_add",
                    arrays(ref, intMatrix(new double[][]{{0}, {2}}), Nd4j.createFromArray(true, true)),
                    arrays(z), NO_I, NO_T, NO_B));
            clearLastErrorOnEveryDevice();
            assertEquals(Nd4j.createFromArray(true, false, true), ref, "the rejected op must not touch its input");
        })));
    }

    private static void assertErrorText(Throwable thrown, String expected) {
        StringBuilder text = new StringBuilder();
        Throwable current = thrown;
        for (int depth = 0; current != null && depth < 16 && current.getCause() != current; depth++) {
            text.append(current.getClass().getName()).append(": ").append(current.getMessage()).append('\n');
            current = current.getCause();
        }
        assertTrue(text.toString().contains(expected), () -> "expected the op error '" + expected + "' in:\n" + text);
    }

    // ── layer_norm_bp (generic/nn/layer_norm.cpp) ──────────────────────────────────────────────────────────────

    /**
     * dLdx = (g*eps - mean(g*eps) - xhat*mean(g*eps*xhat)) / sqrt(var + 1e-5) over the normalized axis, dLdg = sum of
     * eps*xhat and dLdb = sum of eps over every dimension but the channel one, with the population variance.
     */
    @Test
    void layerNormBpMatchesTheAnalyticGradient() {
        int rows = 3;
        int channels = 5;
        long[] shape = {rows, channels};
        double[] x = values(shape, (k, c) -> (k * 3 % 7) - 3 + 0.5 * c[0]);
        double[] gain = values(new long[]{channels}, (k, c) -> 0.5 + 0.25 * k);
        double[] bias = values(new long[]{channels}, (k, c) -> 0.125 * k);
        double[] eps = values(shape, (k, c) -> ((c[0] + 2 * c[1]) % 5) - 2);
        double[] dLdx = new double[x.length];
        double[] dLdg = new double[channels];
        double[] dLdb = new double[channels];
        for (int r = 0; r < rows; r++) {
            double mean = 0;
            for (int c = 0; c < channels; c++) {
                mean += x[r * channels + c] / channels;
            }
            double variance = 0;
            for (int c = 0; c < channels; c++) {
                variance += Math.pow(x[r * channels + c] - mean, 2) / channels;
            }
            double std = Math.sqrt(variance + 1e-5);
            double meanGradient = 0;
            double meanGradientXhat = 0;
            double[] xhat = new double[channels];
            for (int c = 0; c < channels; c++) {
                int k = r * channels + c;
                xhat[c] = (x[k] - mean) / std;
                meanGradient += eps[k] * gain[c] / channels;
                meanGradientXhat += eps[k] * gain[c] * xhat[c] / channels;
                dLdg[c] += eps[k] * xhat[c];
                dLdb[c] += eps[k];
            }
            for (int c = 0; c < channels; c++) {
                int k = r * channels + c;
                dLdx[k] = (eps[k] * gain[c] - meanGradient - xhat[c] * meanGradientXhat) / std;
            }
        }
        run(() -> forEachDevice(device -> {
            for (DataType type : admitted(device, FLOATS)) {
                double tolerance = tolerance(type);
                for (Layout layout : Layout.values()) {
                    for (boolean withBias : new boolean[]{true, false}) {
                        check("device " + device + ", " + type + ", " + layout + (withBias ? ", with" : ", without")
                                + " bias", () -> {
                            Placed dx = output(type, shape, layout);
                            Placed dg = output(type, new long[]{channels}, layout);
                            Placed db = output(type, new long[]{channels}, layout);
                            INDArray xa = place(type, shape, x, layout).array;
                            INDArray ga = place(type, new long[]{channels}, gain, layout).array;
                            INDArray ea = place(type, shape, eps, layout).array;
                            if (withBias) {
                                custom("layer_norm_bp", arrays(xa, ga,
                                        place(type, new long[]{channels}, bias, layout).array, ea),
                                        arrays(dx.array, dg.array, db.array), new long[]{1}, NO_T, NO_B);
                                assertPlaced("dLdb", db, dLdb, tolerance);
                            } else {
                                custom("layer_norm_bp", arrays(xa, ga, ea), arrays(dx.array, dg.array),
                                        new long[]{1}, NO_T, NO_B);
                            }
                            assertPlaced("dLdx", dx, dLdx, tolerance);
                            assertPlaced("dLdg", dg, dLdg, tolerance);
                        });
                    }
                }
            }
        }));
    }

    // ── xw_plus_b / tensormmul ─────────────────────────────────────────────────────────────────────────────────

    /** xw_plus_b.cpp: z = x w + b, with w transposed (bT) and with a rank-3 x flattened to [prod(leading), last]. */
    @Test
    void xwPlusBMatchesMatrixProductPlusBias() {
        double[] x = values(new long[]{6, 4}, (k, c) -> (k % 5) - 2 + 0.5);
        double[] w = values(new long[]{4, 2}, (k, c) -> (k * 5 % 7) * 0.5 - 1.5);
        double[] wT = values(new long[]{2, 4}, (k, c) -> w[(int) (c[1] * 2 + c[0])]);
        double[] b = {0.5, -1};
        double[] z = new double[6 * 2];
        for (int m = 0; m < 6; m++) {
            for (int n = 0; n < 2; n++) {
                double sum = b[n];
                for (int i = 0; i < 4; i++) {
                    sum += x[m * 4 + i] * w[i * 2 + n];
                }
                z[m * 2 + n] = sum;
            }
        }
        double[] x2 = Arrays.copyOf(x, 12);
        double[] z2 = Arrays.copyOf(z, 6);
        run(() -> forEachDevice(device -> {
            for (DataType type : admitted(device, FLOATS)) {
                double tolerance = tolerance(type);
                for (Layout layout : Layout.values()) {
                    String name = "device " + device + ", " + type + ", " + layout;
                    check(name + ", x [3, 4] w [4, 2]", () -> {
                        Placed out = output(type, new long[]{3, 2}, layout);
                        custom("xw_plus_b", arrays(place(type, new long[]{3, 4}, x2, layout).array,
                                place(type, new long[]{4, 2}, w, layout).array,
                                place(type, new long[]{2}, b, layout).array), arrays(out.array), NO_I, NO_T, NO_B);
                        assertPlaced("z", out, z2, tolerance);
                    });
                    check(name + ", transposed w [2, 4]", () -> {
                        Placed out = output(type, new long[]{3, 2}, layout);
                        custom("xw_plus_b", arrays(place(type, new long[]{3, 4}, x2, layout).array,
                                place(type, new long[]{2, 4}, wT, layout).array,
                                place(type, new long[]{2}, b, layout).array), arrays(out.array), new long[]{0, 1},
                                NO_T, NO_B);
                        assertPlaced("z", out, z2, tolerance);
                    });
                    check(name + ", rank-3 x [2, 3, 4]", () -> {
                        Placed out = output(type, new long[]{2, 3, 2}, layout);
                        custom("xw_plus_b", arrays(place(type, new long[]{2, 3, 4}, x, layout).array,
                                place(type, new long[]{4, 2}, w, layout).array,
                                place(type, new long[]{2}, b, layout).array), arrays(out.array), NO_I, NO_T, NO_B);
                        assertPlaced("z", out, z, tolerance);
                    });
                }
            }
        }));
    }

    /**
     * tensormmul (MmulHelper::tensorDot): a [2, 3, 4] contracted over axes (1, 2) with b [4, 3, 5] over axes (1, 0),
     * a plain matrix product, and an empty contraction, which writes zeros.
     */
    @Test
    void tensorMmulContractsTheRequestedAxes() {
        long[] aShape = {2, 3, 4};
        long[] bShape = {4, 3, 5};
        double[] a = values(aShape, (k, c) -> (k % 7) - 3);
        double[] b = values(bShape, (k, c) -> (k * 3 % 5) - 2);
        double[] c3 = new double[2 * 5];
        for (int i = 0; i < 2; i++) {
            for (int n = 0; n < 5; n++) {
                double sum = 0;
                for (int j = 0; j < 3; j++) {
                    for (int k = 0; k < 4; k++) {
                        sum += a[(i * 3 + j) * 4 + k] * b[(k * 3 + j) * 5 + n];
                    }
                }
                c3[i * 5 + n] = sum;
            }
        }
        double[] am = values(new long[]{3, 4}, (k, c) -> (k % 5) - 2);
        double[] bm = values(new long[]{4, 2}, (k, c) -> (k % 3) - 1);
        double[] cm = new double[3 * 2];
        for (int i = 0; i < 3; i++) {
            for (int n = 0; n < 2; n++) {
                for (int k = 0; k < 4; k++) {
                    cm[i * 2 + n] += am[i * 4 + k] * bm[k * 2 + n];
                }
            }
        }
        run(() -> forEachDevice(device -> {
            for (DataType type : admitted(device, TENSORMMUL_TYPES)) {
                double tolerance = tolerance(type);
                for (Layout layout : Layout.values()) {
                    String name = "device " + device + ", " + type + ", " + layout;
                    check(name + ", axes (1, 2) x (1, 0)", () -> {
                        Placed out = output(type, new long[]{2, 5}, layout);
                        custom("tensormmul", arrays(place(type, aShape, a, layout).array,
                                place(type, bShape, b, layout).array), arrays(out.array),
                                new long[]{2, 1, 2, 2, 1, 0}, NO_T, NO_B);
                        assertPlaced("c", out, c3, tolerance);
                    });
                    check(name + ", matrix product", () -> {
                        Placed out = output(type, new long[]{3, 2}, layout);
                        custom("tensormmul", arrays(place(type, new long[]{3, 4}, am, layout).array,
                                place(type, new long[]{4, 2}, bm, layout).array), arrays(out.array),
                                new long[]{1, 1, 1, 0}, NO_T, NO_B);
                        assertPlaced("c", out, cm, tolerance);
                    });
                    check(name + ", empty contraction", () -> {
                        Placed out = output(type, new long[]{2, 3}, layout);
                        custom("tensormmul", arrays(Nd4j.create(type, 2, 0), Nd4j.create(type, 0, 3)),
                                arrays(out.array), new long[]{1, 1, 1, 0}, NO_T, NO_B);
                        assertPlaced("c", out, constant(6, 0), EXACT);
                    });
                }
            }
        }));
    }

    // ── unique / unique_with_counts / listdiff ─────────────────────────────────────────────────────────────────

    /** Values in first-occurrence order, each element's position among them, and (with counts) how often each occurs. */
    @Test
    void uniqueKeepsFirstOccurrenceOrder() {
        double[] x = {3, 1, 3, 2, 1, 5, 3, 2};
        double[] unique = {3, 1, 2, 5};
        double[] indices = {0, 1, 0, 2, 1, 3, 0, 2};
        double[] counts = {3, 2, 2, 1};
        run(() -> forEachDevice(device -> {
            for (DataType type : admitted(device, NUMERIC)) {
                for (Layout layout : Layout.values()) {
                    String name = "device " + device + ", " + type + ", " + layout;
                    check(name + ", unique", () -> {
                        INDArray values = Nd4j.create(type, 4);
                        INDArray positions = Nd4j.create(DataType.LONG, 8);
                        custom("unique", arrays(place(type, new long[]{8}, x, layout).array),
                                arrays(values, positions), NO_I, NO_T, NO_B);
                        assertValues("values", values, unique, EXACT);
                        assertValues("indices", positions, indices, EXACT);
                    });
                    check(name + ", unique_with_counts", () -> {
                        INDArray values = Nd4j.create(type, 4);
                        INDArray positions = Nd4j.create(DataType.LONG, 8);
                        INDArray occurrences = Nd4j.create(DataType.LONG, 4);
                        custom("unique_with_counts", arrays(place(type, new long[]{8}, x, layout).array),
                                arrays(values, positions, occurrences), NO_I, NO_T, NO_B);
                        assertValues("values", values, unique, EXACT);
                        assertValues("indices", positions, indices, EXACT);
                        assertValues("counts", occurrences, counts, EXACT);
                    });
                }
            }
        }));
    }

    /** listdiff.cpp: the values absent from keep and their positions, with an empty keep and with nothing left. */
    @Test
    void listDiffKeepsValuesAbsentFromKeep() {
        double[] values = {1, 2, 3, 4, 5, 6};
        run(() -> forEachDevice(device -> {
            for (DataType type : admitted(device, NUMERIC)) {
                for (Layout layout : Layout.values()) {
                    String name = "device " + device + ", " + type + ", " + layout;
                    check(name + ", keep {1, 3, 5}", () -> {
                        INDArray kept = Nd4j.create(type, 3);
                        INDArray positions = Nd4j.create(DataType.LONG, 3);
                        custom("listdiff", arrays(place(type, new long[]{6}, values, layout).array,
                                place(type, new long[]{3}, new double[]{1, 3, 5}, layout).array),
                                arrays(kept, positions), NO_I, NO_T, NO_B);
                        assertValues("values", kept, new double[]{2, 4, 6}, EXACT);
                        assertValues("indices", positions, new double[]{1, 3, 5}, EXACT);
                    });
                    check(name + ", empty keep", () -> {
                        INDArray kept = Nd4j.create(type, 6);
                        INDArray positions = Nd4j.create(DataType.LONG, 6);
                        custom("listdiff", arrays(place(type, new long[]{6}, values, layout).array,
                                Nd4j.create(type, 0)), arrays(kept, positions), NO_I, NO_T, NO_B);
                        assertValues("values", kept, values, EXACT);
                        assertValues("indices", positions, new double[]{0, 1, 2, 3, 4, 5}, EXACT);
                    });
                    check(name + ", keep covers every value: empty outputs", () -> {
                        INDArray kept = Nd4j.create(type, 0);
                        INDArray positions = Nd4j.create(DataType.LONG, 0);
                        custom("listdiff", arrays(place(type, new long[]{6}, values, layout).array,
                                place(type, new long[]{6}, new double[]{6, 5, 4, 3, 2, 1}, layout).array),
                                arrays(kept, positions), NO_I, NO_T, NO_B);
                        assertEquals(0, kept.length(), "values stay empty");
                        assertEquals(0, positions.length(), "indices stay empty");
                    });
                }
            }
        }));
    }

    // ── linear_copy (generic/shape/linear_copy.cpp) ────────────────────────────────────────────────────────────

    /**
     * linear_copy moves the input buffer's bytes from offset 0 into the output buffer (DataBuffer::memcpy(out, in, 0,
     * 0)), so a [2, 3] input lands in a [3, 2] output in the same C order. Its contract is the buffers, not the
     * arrays' views, so the input layouts here are whole arrays whose newest copy is on the host or the device.
     */
    @Test
    void linearCopyMovesTheRawBuffer() {
        double[] x = values(new long[]{2, 3}, (k, c) -> 1 + 2 * k);
        Layout[] layouts = {Layout.CONTIGUOUS, Layout.DEVICE_NEWEST};
        run(() -> forEachDevice(device -> {
            for (DataType type : admitted(device, NUMERIC)) {
                for (Layout layout : layouts) {
                    check("device " + device + ", " + type + ", " + layout, () -> {
                        Placed z = output(type, new long[]{3, 2}, layout);
                        custom("linear_copy", arrays(place(type, new long[]{2, 3}, x, layout).array,
                                Nd4j.createFromArray(3L, 2L)), arrays(z.array), NO_I, NO_T, NO_B);
                        assertPlaced("z", z, x, EXACT);
                    });
                }
            }
        }));
    }

    // ── bitcast (generic/datatypes/bitcast.cpp) ────────────────────────────────────────────────────────────────

    /**
     * bitcast is linear_copy's DataBuffer::memcpy with an output shaped for the target dtype: the same size keeps the
     * shape, a narrower target appends a trailing dimension of input-size / output-size elements (little-endian, low
     * part first) and a wider target consumes that trailing dimension. Each case checks the stored bits exactly.
     */
    @Test
    void bitcastMovesTheRawBits() {
        double[] floats = {1, -2.5, 0.1, -0.0, 3.0e38, 1.0e-30};
        double[] ints = {0x12345678, -1, 0, -0x7FFFFFFF - 1, 0x7FFFFFFF, -0x01020304};
        long[] floatBits = new long[floats.length];
        for (int k = 0; k < floats.length; k++) {
            floatBits[k] = Float.floatToRawIntBits((float) floats[k]);
        }
        long[] intHalves = new long[2 * ints.length];
        double[] shortPairs = new double[2 * ints.length];
        for (int k = 0; k < ints.length; k++) {
            int v = (int) ints[k];
            intHalves[2 * k] = (short) v;
            intHalves[2 * k + 1] = (short) (v >>> 16);
            shortPairs[2 * k] = intHalves[2 * k];
            shortPairs[2 * k + 1] = intHalves[2 * k + 1];
        }
        long[] intValues = new long[ints.length];
        for (int k = 0; k < ints.length; k++) {
            intValues[k] = (long) ints[k];
        }
        Layout[] layouts = {Layout.CONTIGUOUS, Layout.DEVICE_NEWEST};
        run(() -> forEachDevice(device -> {
            for (Layout layout : layouts) {
                check("device " + device + ", FLOAT -> INT, " + layout, () -> {
                    Placed z = output(DataType.INT, new long[]{2, 3}, layout);
                    custom("bitcast", arrays(place(DataType.FLOAT, new long[]{2, 3}, floats, layout).array),
                            arrays(z.array), new long[]{DataType.INT.toInt()}, NO_T, NO_B);
                    assertLongs("z", z, floatBits);
                });
                check("device " + device + ", INT -> SHORT, " + layout, () -> {
                    Placed z = output(DataType.SHORT, new long[]{2, 3, 2}, layout);
                    custom("bitcast", arrays(place(DataType.INT, new long[]{2, 3}, ints, layout).array),
                            arrays(z.array), new long[]{DataType.SHORT.toInt()}, NO_T, NO_B);
                    assertLongs("z", z, intHalves);
                });
                check("device " + device + ", SHORT -> INT, " + layout, () -> {
                    Placed z = output(DataType.INT, new long[]{2, 3}, layout);
                    custom("bitcast", arrays(place(DataType.SHORT, new long[]{2, 3, 2}, shortPairs, layout).array),
                            arrays(z.array), new long[]{DataType.INT.toInt()}, NO_T, NO_B);
                    assertLongs("z", z, intValues);
                });
            }
        }));
    }

    // ── cast to FLOAT8 (generic/datatypes/cast.cpp, types/float8.h) ───────────────────────────────────────────

    /**
     * cast to FLOAT8 (E4M3FN) and FLOAT8_E5M2 encodes like float8.h: the nearest value, ties to the even encoding.
     * NaN becomes 0x7F. E4M3FN saturates a finite value beyond 448 and turns an infinity into the NaN of its sign;
     * E5M2 rounds from 61440 (the midpoint above 57344) and infinities to infinity. A DOUBLE narrows once, through
     * the float rounded to odd. The sources are every finite encoding of both signs, every midpoint between
     * neighbours, the values just either side of each midpoint and the specials. The oracle searches the encodings
     * for the nearest, independently of the device's bit arithmetic; the bytes are read back through bitcast.
     */
    @Test
    void castEncodesFloat8LikeTheNativeCodec() {
        run(() -> forEachDevice(device -> {
            for (DataType target : new DataType[]{DataType.FLOAT8, DataType.FLOAT8_E5M2}) {
                boolean e5m2 = target == DataType.FLOAT8_E5M2;
                for (DataType source : admitted(device, DataType.FLOAT, DataType.DOUBLE, DataType.HALF, DataType.INT)) {
                    double[] x = float8Sources(source, e5m2);
                    long[] expected = new long[x.length];
                    for (int k = 0; k < x.length; k++) {
                        expected[k] = float8Encode(x[k], e5m2);
                    }
                    long[] shape = {x.length};
                    for (Layout layout : Layout.values()) {
                        check("device " + device + ", " + source + " -> " + target + ", " + layout, () -> {
                            INDArray z = Nd4j.create(target, shape);
                            custom("cast", arrays(place(source, shape, x, layout).array), arrays(z),
                                    new long[]{target.toInt()}, NO_T, NO_B);
                            INDArray bytes = Nd4j.create(DataType.UBYTE, shape);
                            custom("bitcast", arrays(z), arrays(bytes), new long[]{DataType.UBYTE.toInt()}, NO_T,
                                    NO_B);
                            assertLongs("z bytes", new Placed(bytes, null, 0), expected);
                        });
                    }
                }
            }
        }));
    }

    /** float8.h's value of {@code code}: NaN where the format holds none. */
    private static double float8Value(int code, boolean e5m2) {
        int mantissaBits = e5m2 ? 2 : 3;
        int mantissaMax = (1 << mantissaBits) - 1;
        int exponentField = (code & 0x7F) >> mantissaBits;
        int mantissa = code & mantissaMax;
        int exponentMax = (1 << (7 - mantissaBits)) - 1;
        double magnitude;
        if (exponentField == exponentMax && (e5m2 || mantissa == mantissaMax)) {
            magnitude = e5m2 && mantissa == 0 ? Double.POSITIVE_INFINITY : Double.NaN;
        } else {
            int bias = e5m2 ? 15 : 7;
            double significand = (exponentField == 0 ? 0 : 1) + mantissa / (double) (1 << mantissaBits);
            magnitude = Math.scalb(significand, Math.max(exponentField, 1) - bias);
        }
        return (code & 0x80) != 0 ? -magnitude : magnitude;
    }

    /** The nearest encoding of {@code value}, ties to the even one, with float8.h's overflow, infinity and NaN rules. */
    private static int float8Encode(double value, boolean e5m2) {
        if (Double.isNaN(value)) {
            return 0x7F;
        }
        int sign = Double.doubleToRawLongBits(value) < 0 ? 0x80 : 0;
        double magnitude = Math.abs(value);
        if (Double.isInfinite(magnitude)) {
            return sign | (e5m2 ? 0x7C : 0x7F);
        }
        if (e5m2 ? magnitude >= 61440 : magnitude > 448) {
            return sign | (e5m2 ? 0x7C : 0x7E);
        }
        int largest = e5m2 ? 0x7B : 0x7E;
        int best = 0;
        double bestDistance = magnitude;
        for (int code = 1; code <= largest; code++) {
            double distance = Math.abs(float8Value(code, e5m2) - magnitude);
            if (distance < bestDistance || (distance == bestDistance && (code & 1) == 0)) {
                best = code;
                bestDistance = distance;
            }
        }
        return sign | best;
    }

    /**
     * Sources {@code source} holds exactly: every finite encoding and the midpoint above it, both signs. A FLOAT also
     * gets each midpoint's float neighbours, a DOUBLE the doubles 2^-40 relatively either side, which round to the
     * midpoint as floats. Then the overflow edges and the specials.
     */
    private static double[] float8Sources(DataType source, boolean e5m2) {
        List<Double> values = new ArrayList<>();
        if (source == DataType.INT) {
            for (long v : new long[]{0, 1, -1, 3, -17, 100, 448, 449, 464, 465, 500, -500, 57344, 61439, 61440, 65536,
                    (1L << 24) + 1, Integer.MAX_VALUE, Integer.MIN_VALUE}) {
                values.add((double) v);
            }
        } else {
            int largest = e5m2 ? 0x7B : 0x7E;
            for (int code = 0; code <= largest; code++) {
                double value = float8Value(code, e5m2);
                double midpoint = (value + (code < largest ? float8Value(code + 1, e5m2) : e5m2 ? 65536 : 480)) / 2;
                for (double sign : new double[]{1, -1}) {
                    values.add(sign * value);
                    values.add(sign * midpoint);
                    if (source == DataType.FLOAT) {
                        values.add((double) Math.nextUp((float) (sign * midpoint)));
                        values.add((double) Math.nextDown((float) (sign * midpoint)));
                    } else if (source == DataType.DOUBLE) {
                        values.add(sign * midpoint * (1 + Math.scalb(1.0, -40)));
                        values.add(sign * midpoint * (1 - Math.scalb(1.0, -40)));
                    }
                }
            }
            for (double special : new double[]{-0.0, Double.NaN, Double.POSITIVE_INFINITY,
                    Double.NEGATIVE_INFINITY, 448, 449, 465, 480, 57344, 61440, 65504, -65504}) {
                values.add(special);
            }
            // 61439 lies between two HALF values
            if (source == DataType.FLOAT) {
                for (float special : new float[]{61439, Float.MIN_VALUE, -Float.MIN_VALUE, Float.MAX_VALUE, 1e30f}) {
                    values.add((double) special);
                }
            } else if (source == DataType.DOUBLE) {
                for (double special : new double[]{61439, 1e300, -1e300, 1e-300, Double.MIN_VALUE}) {
                    values.add(special);
                }
            } else {
                values.add(Math.scalb(1.0, -24));
            }
        }
        double[] result = new double[values.size()];
        for (int k = 0; k < result.length; k++) {
            result[k] = values.get(k);
        }
        return result;
    }

    // ── Legacy invocations the Vulkan executor accepts (ops.h CompareAndSet / CompareAndReplace / ...) ─────────

    /** CompareAndSet with one input is TRANSFORM_SAME 13 (CompareAndSetTransform): d becomes set where the mode holds. */
    @Test
    void transformCompareAndSetHonoursEveryMode() {
        double set = 42;
        run(() -> forEachDevice(device -> {
            for (DataType type : admitted(device, FLOATS)) {
                for (Layout layout : Layout.values()) {
                    for (Condition condition : everyConditionMode()) {
                        int mode = condition.conditionType().index;
                        check("device " + device + ", " + type + ", " + layout + ", mode " + mode, () -> {
                            double compare = roundTrip(type, condition.getValue());
                            double[] expected = new double[MATCH_VALUES.length];
                            for (int i = 0; i < expected.length; i++) {
                                expected[i] = compareAndSetTransform(MATCH_VALUES[i], compare, set,
                                        condition.epsThreshold(), mode);
                            }
                            long[] shape = {MATCH_VALUES.length};
                            Placed z = output(type, shape, layout);
                            exec(new CompareAndSet(place(type, shape, MATCH_VALUES, layout).array, z.array, set,
                                    condition));
                            assertPlaced("z", z, expected, EXACT);
                        });
                    }
                }
            }
        }));
    }

    /** CompareAndSet with two inputs is PAIRWISE 12: y where the mode holds (on y; modes 12-14 on x), else x. */
    @Test
    void pairwiseCompareAndSetHonoursEveryMode() {
        run(() -> forEachDevice(device -> {
            for (DataType type : admitted(device, FLOATS)) {
                for (Layout layout : Layout.values()) {
                    for (Condition condition : everyConditionMode()) {
                        int mode = condition.conditionType().index;
                        check("device " + device + ", " + type + ", " + layout + ", mode " + mode, () -> {
                            double compare = roundTrip(type, condition.getValue());
                            double[] expected = new double[MATCH_VALUES.length];
                            for (int i = 0; i < expected.length; i++) {
                                expected[i] = compareAndSet(MATCH_VALUES[i], MATCH_OTHERS[i], compare,
                                        condition.epsThreshold(), mode);
                            }
                            long[] shape = {MATCH_VALUES.length};
                            Placed z = output(type, shape, layout);
                            exec(new CompareAndSet(place(type, shape, MATCH_VALUES, layout).array,
                                    place(type, shape, MATCH_OTHERS, layout).array, z.array, condition));
                            assertPlaced("z", z, expected, EXACT);
                        });
                    }
                }
            }
        }));
    }

    /** CompareAndReplace is PAIRWISE 13: y where the mode holds on x, else x. */
    @Test
    void pairwiseCompareAndReplaceHonoursEveryMode() {
        run(() -> forEachDevice(device -> {
            for (DataType type : admitted(device, FLOATS)) {
                for (Layout layout : Layout.values()) {
                    for (Condition condition : everyConditionMode()) {
                        int mode = condition.conditionType().index;
                        check("device " + device + ", " + type + ", " + layout + ", mode " + mode, () -> {
                            double compare = roundTrip(type, condition.getValue());
                            double[] expected = new double[MATCH_VALUES.length];
                            for (int i = 0; i < expected.length; i++) {
                                expected[i] = compareAndReplace(MATCH_VALUES[i], MATCH_OTHERS[i], compare,
                                        condition.epsThreshold(), mode);
                            }
                            long[] shape = {MATCH_VALUES.length};
                            Placed z = output(type, shape, layout);
                            exec(new CompareAndReplace(place(type, shape, MATCH_VALUES, layout).array,
                                    place(type, shape, MATCH_OTHERS, layout).array, z.array, condition));
                            assertPlaced("z", z, expected, EXACT);
                        });
                    }
                }
            }
        }));
    }

    /**
     * SCALAR 33 is CompareAndSet with the scalar as d2, reading {compare, set, eps, mode} from its extra parameters.
     * No Java op class issues it, so the test calls NativeOps.execScalar.
     */
    @Test
    void scalarCompareAndSetHonoursEveryMode() {
        double[] scalars = {2.5, -7, Double.NaN, Double.POSITIVE_INFINITY};
        run(() -> forEachDevice(device -> {
            for (DataType type : admitted(device, FLOATS)) {
                for (Layout layout : Layout.values()) {
                    for (double scalar : scalars) {
                        for (int mode = 0; mode < 16; mode++) {
                            int m = mode;
                            double compare = m == 6 || m == 7 || m == 12 || m == 13 ? 3 : 2.5;
                            double eps = 1e-5;
                            check("device " + device + ", " + type + ", " + layout + ", scalar " + scalar + ", mode "
                                    + m, () -> {
                                double[] expected = new double[MATCH_VALUES.length];
                                for (int i = 0; i < expected.length; i++) {
                                    expected[i] = compareAndSet(MATCH_VALUES[i], scalar, compare, eps, m);
                                }
                                long[] shape = {MATCH_VALUES.length};
                                INDArray x = place(type, shape, MATCH_VALUES, layout).array;
                                Placed z = output(type, shape, layout);
                                INDArray params = host(type, new long[]{4}, new double[]{compare, 0, eps, m});
                                ops.clearLastError();
                                try (OpaqueNDArray xo = OpaqueNDArray.fromINDArrayUncached(x);
                                     OpaqueNDArray zo = OpaqueNDArray.fromINDArrayUncached(z.array);
                                     OpaqueNDArray so = OpaqueNDArray.fromINDArrayUncached(Nd4j.scalar(type, scalar))) {
                                    ops.execScalar(null, SCALAR_COMPARE_AND_SET, xo, zo, so,
                                            params.data().addressPointer());
                                    assertNoNativeError("execScalar CompareAndSet");
                                }
                                assertPlaced("z", z, expected, EXACT);
                            });
                        }
                    }
                }
            }
        }));
    }

    /** TRANSFORM_SAME 19 (ClipByValue) reads {min, max}: d > max ? max : (d < min ? min : d), NaN passing through. */
    @Test
    void transformClipByValueReadsItsBounds() {
        double[] x = {-5, -1, 0, 0.5, 2, 7, Double.NaN, Double.POSITIVE_INFINITY, Double.NEGATIVE_INFINITY};
        double[][] bounds = {{-1, 2}, {0, 0.5}};
        run(() -> forEachDevice(device -> {
            for (DataType type : admitted(device, FLOATS)) {
                for (Layout layout : Layout.values()) {
                    for (double[] bound : bounds) {
                        double[] expected = new double[x.length];
                        for (int i = 0; i < x.length; i++) {
                            expected[i] = x[i] > bound[1] ? bound[1] : (x[i] < bound[0] ? bound[0] : x[i]);
                        }
                        check("device " + device + ", " + type + ", " + layout + ", bounds "
                                + Arrays.toString(bound), () -> {
                            long[] shape = {x.length};
                            INDArray xa = place(type, shape, x, layout).array;
                            Placed z = output(type, shape, layout);
                            INDArray params = host(type, new long[]{2}, bound);
                            ops.clearLastError();
                            try (OpaqueNDArray xo = OpaqueNDArray.fromINDArrayUncached(xa);
                                 OpaqueNDArray zo = OpaqueNDArray.fromINDArrayUncached(z.array)) {
                                ops.execTransformSame(null, TRANSFORM_SAME_CLIP_BY_VALUE, xo,
                                        params.data().addressPointer(), zo);
                                assertNoNativeError("execTransformSame ClipByValue");
                            }
                            assertPlaced("z", z, expected, EXACT);
                        });
                    }
                }
            }
        }));
    }

    /**
     * clipbyvalue's declarable 3-input form (generic/transforms/clip_by_value.cpp, the ONNX calling convention:
     * {@code block.width() >= 3} skips the tArgs and reads {@code min}/{@code max} as input tensors) clips against
     * ELEMENT 0 of the min/max tensors only, whatever their shape: {@code x > max[0] ? max[0] : (x < min[0] ? min[0]
     * : x)}. The multi-element bound case below gives every element past 0 a value that would change the result
     * under a per-lane broadcast (the wrong lowering for this op), so it only passes if element 0 alone is read.
     */
    @Test
    void declarableClipByValueTensorBoundsUseElementZero() {
        double[] x = {-5, -1, 0, 0.5, 2, 7, Double.NaN, Double.POSITIVE_INFINITY, Double.NEGATIVE_INFINITY};
        double[][] mins = {{-1}, {0}, {-1, 5, -5, 5, -5, 5, -5, 5, -5}};
        double[][] maxs = {{2}, {0.5}, {2, -5, 5, -5, 5, -5, 5, -5, 5}};
        run(() -> forEachDevice(device -> {
            for (DataType type : admitted(device, FLOATS)) {
                for (Layout layout : Layout.values()) {
                    for (int b = 0; b < mins.length; b++) {
                        final double[] min = mins[b];
                        final double[] max = maxs[b];
                        final double lo = min[0];
                        final double hi = max[0];
                        double[] expected = new double[x.length];
                        for (int i = 0; i < x.length; i++) {
                            expected[i] = x[i] > hi ? hi : (x[i] < lo ? lo : x[i]);
                        }
                        check("device " + device + ", " + type + ", " + layout + ", bounds " + lo + ".." + hi
                                + " (" + min.length + " elements)", () -> {
                            long[] shape = {x.length};
                            INDArray xa = place(type, shape, x, layout).array;
                            Placed z = output(type, shape, layout);
                            INDArray minArr = place(type, new long[]{min.length}, min, Layout.DEVICE_NEWEST).array;
                            INDArray maxArr = place(type, new long[]{max.length}, max, Layout.DEVICE_NEWEST).array;
                            custom("clipbyvalue", arrays(xa, minArr, maxArr), arrays(z.array), NO_I, NO_T, NO_B);
                            assertPlaced("z", z, expected, EXACT);
                        });
                    }
                    // An empty bound: native clip_by_value reads min->e<T>(0) / max->e<T>(0)
                    // unconditionally (generic/transforms/clip_by_value.cpp), which throws for a
                    // 0-length array -- there is no element 0 to read. The scalarBoundInputs
                    // admission fix (VulkanSegmentRecorder.cpp) must reject this at kexpr
                    // admission time; letting it through would load element 0 of an empty
                    // device buffer through the all-zero affine map an admitted scalar bound
                    // gets. Must not produce a value: z keeps its background sentinel.
                    check("device " + device + ", " + type + ", " + layout + ", empty bound", () -> {
                        long[] shape = {x.length};
                        INDArray xa = place(type, shape, x, layout).array;
                        Placed z = output(type, shape, layout);
                        INDArray emptyMin =
                                place(type, new long[]{0}, new double[0], Layout.DEVICE_NEWEST).array;
                        INDArray maxArr =
                                place(type, new long[]{1}, new double[]{2}, Layout.DEVICE_NEWEST).array;
                        assertThrows(Throwable.class, () -> custom("clipbyvalue",
                                arrays(xa, emptyMin, maxArr), arrays(z.array), NO_I, NO_T, NO_B));
                        clearLastErrorOnEveryDevice();
                        assertPlaced("z", z, constant(x.length, background(type)), EXACT);
                    });
                }
            }
        }));
    }

    /** REDUCE_FLOAT 6 (NormP) reads p: (sum |x|^p)^(1/p), whole-array and along dimension 1. */
    @Test
    void normPReadsItsExponent() {
        long[] shape = {2, 4};
        double[] x = {-2, -1, 0.5, 1, 1.5, 2, 3, -4};
        double[] exponents = {3, 1.5};
        run(() -> forEachDevice(device -> {
            for (DataType type : admitted(device, FLOATS)) {
                double tolerance = tolerance(type);
                for (Layout layout : Layout.values()) {
                    for (double p : exponents) {
                        double whole = normP(x, 0, 8, p);
                        double[] rows = {normP(x, 0, 4, p), normP(x, 4, 8, p)};
                        INDArray params = host(type, new long[]{1}, new double[]{p});
                        String name = "device " + device + ", " + type + ", " + layout + ", p " + p;
                        check(name + ", whole array", () -> {
                            INDArray xa = place(type, shape, x, layout).array;
                            INDArray z = Nd4j.scalar(type, 0.0);
                            ops.clearLastError();
                            try (OpaqueNDArray xo = OpaqueNDArray.fromINDArrayUncached(xa);
                                 OpaqueNDArray zo = OpaqueNDArray.fromINDArrayUncached(z)) {
                                ops.execReduceFloat(null, REDUCE_FLOAT_NORM_P, xo, params.data().addressPointer(), zo);
                                assertNoNativeError("execReduceFloat NormP");
                            }
                            assertValues("norm", z, new double[]{whole}, tolerance);
                        });
                        check(name + ", along dimension 1", () -> {
                            INDArray xa = place(type, shape, x, layout).array;
                            INDArray z = Nd4j.create(type, 2);
                            ops.clearLastError();
                            try (OpaqueNDArray xo = OpaqueNDArray.fromINDArrayUncached(xa);
                                 OpaqueNDArray zo = OpaqueNDArray.fromINDArrayUncached(z);
                                 OpaqueNDArray d = OpaqueNDArray.fromINDArrayUncached(Nd4j.createFromArray(1L))) {
                                ops.execReduceFloat2(null, REDUCE_FLOAT_NORM_P, xo, params.data().addressPointer(), zo,
                                        d);
                                assertNoNativeError("execReduceFloat2 NormP");
                            }
                            assertValues("norms", z, rows, tolerance);
                        });
                    }
                }
            }
        }));
    }

    /**
     * reduce3 extra parameters {seed0, seed1, eps}: CUDA's reduce3 kernels start the accumulators at zero and never
     * read the seeds, so nonzero seeds give the unseeded result.
     */
    @Test
    void reduce3IgnoresAccumulatorSeeds() {
        long[] shape = {2, 4};
        double[] x = {-2, -1, 0.5, 1, 1.5, 2, 3, -4};
        double[] y = {1, -3, 2, 0.5, -1, 2.5, 1, 2};
        run(() -> forEachDevice(device -> {
            for (DataType type : admitted(device, FLOATS)) {
                double tolerance = tolerance(type);
                INDArray params = host(type, new long[]{3}, new double[]{5, 7, 0});
                for (Layout layout : Layout.values()) {
                    for (int o = 0; o < REDUCE3_OPS.length; o++) {
                        int opNum = REDUCE3_OPS[o];
                        double whole = reduce3(opNum, x, y, 0, 8);
                        double[] rows = {reduce3(opNum, x, y, 0, 4), reduce3(opNum, x, y, 4, 8)};
                        String name = "device " + device + ", " + type + ", " + layout + ", " + REDUCE3_NAMES[o];
                        check(name + ", whole array", () -> {
                            INDArray z = Nd4j.scalar(type, 0.0);
                            ops.clearLastError();
                            try (OpaqueNDArray xo = OpaqueNDArray.fromINDArrayUncached(place(type, shape, x, layout).array);
                                 OpaqueNDArray yo = OpaqueNDArray.fromINDArrayUncached(place(type, shape, y, layout).array);
                                 OpaqueNDArray zo = OpaqueNDArray.fromINDArrayUncached(z)) {
                                ops.execReduce3(null, opNum, xo, params.data().addressPointer(), yo, zo);
                                assertNoNativeError("execReduce3");
                            }
                            assertValues("result", z, new double[]{whole}, tolerance);
                        });
                        check(name + ", along dimension 1", () -> {
                            INDArray z = Nd4j.create(type, 2);
                            ops.clearLastError();
                            try (OpaqueNDArray xo = OpaqueNDArray.fromINDArrayUncached(place(type, shape, x, layout).array);
                                 OpaqueNDArray yo = OpaqueNDArray.fromINDArrayUncached(place(type, shape, y, layout).array);
                                 OpaqueNDArray zo = OpaqueNDArray.fromINDArrayUncached(z);
                                 OpaqueNDArray d = OpaqueNDArray.fromINDArrayUncached(Nd4j.createFromArray(1L))) {
                                ops.execReduce3Tad(null, opNum, xo, params.data().addressPointer(), yo, zo, d);
                                assertNoNativeError("execReduce3Tad");
                            }
                            assertValues("results", z, rows, tolerance);
                        });
                    }
                }
            }
        }));
    }

    // ── Single-rank collectives (legacy/vulkan/NativeOps_dsp_collectives.cpp) ──────────────────────────────────

    /**
     * A one-rank communicator on each device: AllReduce and ReduceScatter copy every element of every collective
     * datatype code (so the byte count follows the code's element size), a grouped Send/Recv pair to this rank
     * copies the send buffer, nested groups launch only at the outermost end, and malformed calls fail.
     */
    @Test
    void singletonCollectivesCopyEveryDatatype() {
        run(() -> forEachDevice(device -> {
            Pointer comm = ops.ncclCommInit(1, 0, device);
            if (comm == null || comm.isNull()) {
                String error = ops.lastErrorMessage();
                check("device " + device + ", ncclCommInit(1, 0, " + device + ")", () -> fail("returned null: " + error));
                return;
            }
            try {
                for (int t = 0; t < NCCL_TYPES.length; t++) {
                    DataType type = NCCL_TYPES[t];
                    int code = NCCL_CODES[t];
                    String name = "device " + device + ", " + type + " (code " + code + ")";
                    check(name + ", AllReduce SUM", () -> {
                        INDArray src = collectiveSource(type);
                        INDArray dst = collectiveTarget(type);
                        assertCollective("AllReduce", ops.ncclDoAllReduce(comm, special(src), special(dst),
                                src.length(), code, NCCL_SUM, null));
                        assertValues("received", deviceResult(dst), read(src), EXACT);
                    });
                    check(name + ", ReduceScatter SUM", () -> {
                        INDArray src = collectiveSource(type);
                        INDArray dst = collectiveTarget(type);
                        assertCollective("ReduceScatter", ops.ncclDoReduceScatter(comm, special(src), special(dst),
                                src.length(), code, NCCL_SUM, null));
                        assertValues("received", deviceResult(dst), read(src), EXACT);
                    });
                    check(name + ", grouped Send/Recv to this rank", () -> {
                        INDArray src = collectiveSource(type);
                        INDArray dst = collectiveTarget(type);
                        assertCollective("ncclGroupStart", ops.ncclGroupStart());
                        assertCollective("Send", ops.ncclDoSend(comm, special(src), src.length(), code, 0, null));
                        assertCollective("Recv", ops.ncclDoRecv(comm, special(dst), dst.length(), code, 0, null));
                        assertCollective("ncclGroupEnd", ops.ncclGroupEnd());
                        assertValues("received", deviceResult(dst), read(src), EXACT);
                    });
                }
                check("device " + device + ", nested groups launch at the outermost end", () -> {
                    INDArray src = collectiveSource(DataType.FLOAT);
                    INDArray dst = collectiveTarget(DataType.FLOAT);
                    double[] before = read(dst);
                    assertCollective("outer ncclGroupStart", ops.ncclGroupStart());
                    assertCollective("inner ncclGroupStart", ops.ncclGroupStart());
                    assertCollective("Send", ops.ncclDoSend(comm, special(src), src.length(), 5, 0, null));
                    assertCollective("Recv", ops.ncclDoRecv(comm, special(dst), dst.length(), 5, 0, null));
                    assertCollective("inner ncclGroupEnd", ops.ncclGroupEnd());
                    assertValues("after the inner end", deviceResult(dst), before, EXACT);
                    assertCollective("outer ncclGroupEnd", ops.ncclGroupEnd());
                    assertValues("after the outer end", deviceResult(dst), read(src), EXACT);
                });
                check("device " + device + ", a Send outside a group fails", () -> {
                    INDArray src = collectiveSource(DataType.FLOAT);
                    assertNotEquals(0, ops.ncclDoSend(comm, special(src), src.length(), 5, 0, null));
                    ops.clearLastError();
                });
                check("device " + device + ", a Send without a matching Recv fails the group", () -> {
                    INDArray src = collectiveSource(DataType.FLOAT);
                    assertCollective("ncclGroupStart", ops.ncclGroupStart());
                    assertCollective("Send", ops.ncclDoSend(comm, special(src), src.length(), 5, 0, null));
                    assertNotEquals(0, ops.ncclGroupEnd());
                    ops.clearLastError();
                });
                check("device " + device + ", a Send/Recv count mismatch fails the group", () -> {
                    INDArray src = collectiveSource(DataType.FLOAT);
                    INDArray dst = collectiveTarget(DataType.FLOAT);
                    assertCollective("ncclGroupStart", ops.ncclGroupStart());
                    assertCollective("Send", ops.ncclDoSend(comm, special(src), src.length(), 5, 0, null));
                    assertCollective("Recv", ops.ncclDoRecv(comm, special(dst), dst.length() - 1, 5, 0, null));
                    assertNotEquals(0, ops.ncclGroupEnd());
                    ops.clearLastError();
                });
                check("device " + device + ", an unknown datatype code fails", () -> {
                    INDArray src = collectiveSource(DataType.FLOAT);
                    assertCollective("ncclGroupStart", ops.ncclGroupStart());
                    assertNotEquals(0, ops.ncclDoSend(comm, special(src), src.length(), 4, 0, null));
                    ops.clearLastError();
                    assertCollective("ncclGroupEnd of the emptied group", ops.ncclGroupEnd());
                });
                check("device " + device + ", an unknown reduction fails", () -> {
                    INDArray src = collectiveSource(DataType.FLOAT);
                    INDArray dst = collectiveTarget(DataType.FLOAT);
                    assertNotEquals(0, ops.ncclDoAllReduce(comm, special(src), special(dst), src.length(), 5, 5,
                            null));
                    ops.clearLastError();
                });
            } finally {
                ops.ncclCommDestroy(comm);
            }
        }));
    }

    // ── Collective helpers ─────────────────────────────────────────────────────────────────────────────────────

    private static INDArray collectiveSource(DataType type) {
        double[] values;
        if (type == DataType.UBYTE) {
            values = new double[]{0, 1, 2, 3, 4, 100, 200, 255};
        } else if (type == DataType.BYTE || type == DataType.INT || type == DataType.LONG) {
            values = new double[]{-4, -1, 0, 1, 2, 3, 7, 100};
        } else {
            values = new double[]{-4.5, -1, 0, 0.25, 2, 3.5, 7, 100};
        }
        return host(type, new long[]{values.length}, values);
    }

    private static INDArray collectiveTarget(DataType type) {
        return host(type, new long[]{8}, constant(8, 9));
    }

    /** The allocation-identity device pointer the collective ABI takes, with the device copy current. */
    private Pointer special(INDArray array) {
        ops.dbSyncToSpecial(array.data().opaqueBuffer());
        Pointer pointer = ops.dbSpecialBuffer(array.data().opaqueBuffer());
        assertNotNull(pointer, "device buffer");
        return pointer;
    }

    /** Waits for the current device's default stream, then marks the device copy newest so a read fetches it. */
    private INDArray deviceResult(INDArray array) {
        assertEquals(1, ops.streamSynchronize(null), () -> "streamSynchronize: " + ops.lastErrorMessage());
        ((HybridDataBuffer) array.data()).markDeviceDirty();
        return array;
    }

    private void assertCollective(String call, int status) {
        String message = ops.lastErrorMessage();
        assertEquals(0, status, () -> call + " returned " + status + ": " + message);
    }

    // ── CPU references ─────────────────────────────────────────────────────────────────────────────────────────

    /** ops.h ShiftLeft/ShiftRight/IntAnd/IntOr/IntXor/CyclicShiftLeft/CyclicShiftRight in the operand width. */
    private static long bitwise(String op, boolean wide, long x, long y) {
        switch (op) {
            case "shift_bits": return wide ? x << y : (int) x << (int) y;
            case "rshift_bits": return wide ? x >> y : (int) x >> (int) y;
            case "bitwise_and": return x & y;
            case "bitwise_or": return x | y;
            case "bitwise_xor": return x ^ y;
            case "cyclic_shift_bits": return wide ? Long.rotateLeft(x, (int) y) : Integer.rotateLeft((int) x, (int) y);
            case "cyclic_rshift_bits":
                return wide ? Long.rotateRight(x, (int) y) : Integer.rotateRight((int) x, (int) y);
            default: throw new IllegalArgumentException(op);
        }
    }

    /** The C-order coordinates of the true elements, flattened [numTrue, rank]. */
    private static double[] trueCoordinates(double[] cond, long[] shape) {
        List<Double> coordinates = new ArrayList<>();
        for (int k = 0; k < cond.length; k++) {
            if (cond[k] != 0) {
                for (long c : coords(k, shape)) {
                    coordinates.add((double) c);
                }
            }
        }
        double[] result = new double[coordinates.size()];
        for (int i = 0; i < result.length; i++) {
            result[i] = coordinates.get(i);
        }
        return result;
    }

    /**
     * helpers pad: mode 0 CONSTANT writes {@code value} outside x, mode 1 REFLECT mirrors about the edge element,
     * mode 2 SYMMETRIC mirrors including it.
     */
    private static double[] padded(double[] x, long[] xShape, long[][] pads, int mode, double value) {
        long[] zShape = new long[xShape.length];
        for (int d = 0; d < xShape.length; d++) {
            zShape[d] = xShape[d] + pads[d][0] + pads[d][1];
        }
        return values(zShape, (k, c) -> {
            long[] source = new long[c.length];
            for (int d = 0; d < c.length; d++) {
                long n = xShape[d];
                long i = c[d] - pads[d][0];
                if (i < 0 || i >= n) {
                    if (mode == 0) {
                        return value;
                    }
                    if (i < 0) {
                        i = mode == 1 ? -i : -i - 1;
                    } else {
                        i = mode == 1 ? 2 * (n - 1) - i : 2 * n - 1 - i;
                    }
                }
                source[d] = i;
            }
            return x[(int) linear(source, xShape)];
        });
    }

    private static double normP(double[] x, int from, int to, double p) {
        double sum = 0;
        for (int i = from; i < to; i++) {
            sum += Math.pow(Math.abs(x[i]), p);
        }
        return Math.pow(sum, 1 / p);
    }

    private static double reduce3(int opNum, double[] x, double[] y, int from, int to) {
        double a = 0;
        double xx = 0;
        double yy = 0;
        for (int i = from; i < to; i++) {
            switch (opNum) {
                case 0: a += Math.abs(x[i] - y[i]); break;
                case 1: a += (x[i] - y[i]) * (x[i] - y[i]); break;
                default:
                    a += x[i] * y[i];
                    xx += x[i] * x[i];
                    yy += y[i] * y[i];
                    break;
            }
        }
        switch (opNum) {
            case 0: return a;
            case 1: return Math.sqrt(a);
            default: return a / (Math.sqrt(xx) * Math.sqrt(yy));
        }
    }

    /** One condition for each of the sixteen modes, with finite comparands. */
    private static List<Condition> everyConditionMode() {
        List<Condition> conditions = Arrays.asList(Conditions.epsEquals(2.5), Conditions.epsNotEquals(2.5),
                Conditions.lessThan(0), Conditions.greaterThan(2), Conditions.lessThanOrEqual(0),
                Conditions.greaterThanOrEqual(3), Conditions.absLessThan(2), Conditions.absGreaterThan(2),
                Conditions.isInfinite(), Conditions.isNan(), Conditions.absEquals(3), Conditions.notEquals(3),
                Conditions.absGreaterThanOrEqual(3), Conditions.absLessThanOrEqual(1), Conditions.isFinite(),
                Conditions.notFinite());
        boolean[] seen = new boolean[16];
        for (Condition condition : conditions) {
            seen[condition.conditionType().index] = true;
        }
        for (int mode = 0; mode < seen.length; mode++) {
            assertTrue(seen[mode], "no condition covers mode " + mode);
        }
        return conditions;
    }

    /** The shared condition of modes 0-13 (8 is isinf, 9 isnan). */
    private static boolean holds(double d, double compare, double eps, int mode) {
        switch (mode) {
            case 0: return Math.abs(d - compare) <= eps;
            case 1: return Math.abs(d - compare) > eps;
            case 2: return d < compare;
            case 3: return d > compare;
            case 4: return d <= compare;
            case 5: return d >= compare;
            case 6: return Math.abs(d) < compare;
            case 7: return Math.abs(d) > compare;
            case 8: return Double.isInfinite(d);
            case 9: return Double.isNaN(d);
            case 10: return d == compare;
            case 11: return d != compare;
            case 12: return Math.abs(d) >= compare;
            case 13: return Math.abs(d) <= compare;
            default: throw new IllegalArgumentException("mode " + mode);
        }
    }

    /** ops.h CompareAndSetTransform: set where the mode holds on d; mode 14 returns compare, mode 15 d. */
    private static double compareAndSetTransform(double d, double compare, double set, double eps, int mode) {
        switch (mode) {
            case 14: return !Double.isInfinite(d) ? compare : d;
            case 15: return d;
            default: return holds(d, compare, eps, mode) ? set : d;
        }
    }

    /** ops.h CompareAndSet: y where the mode holds on y (modes 12-14 test x; 15 is isinf(y)), else x. */
    private static double compareAndSet(double x, double y, double compare, double eps, int mode) {
        switch (mode) {
            case 12:
            case 13: return holds(x, compare, eps, mode) ? y : x;
            case 14: return !Double.isInfinite(x) ? y : x;
            case 15: return Double.isInfinite(y) ? y : x;
            default: return holds(y, compare, eps, mode) ? y : x;
        }
    }

    /** ops.h CompareAndReplace: y where the mode holds on x (15 is isinf(x), 14 !isinf(x)), else x. */
    private static double compareAndReplace(double x, double y, double compare, double eps, int mode) {
        switch (mode) {
            case 14: return !Double.isInfinite(x) ? y : x;
            case 15: return Double.isInfinite(x) ? y : x;
            default: return holds(x, compare, eps, mode) ? y : x;
        }
    }

    // ── Arrays ─────────────────────────────────────────────────────────────────────────────────────────────────

    private static void exec(Op op) {
        Nd4j.getExecutioner().exec(op);
    }

    /** Runs custom op {@code name}, passing each argument list only when it is not empty. */
    private static void custom(String name, INDArray[] inputs, INDArray[] outputs, long[] iArgs, double[] tArgs,
                               boolean[] bArgs) {
        DynamicCustomOp.DynamicCustomOpsBuilder builder =
                DynamicCustomOp.builder(name).addInputs(inputs).addOutputs(outputs);
        if (iArgs.length > 0) {
            builder.addIntegerArguments(iArgs);
        }
        if (tArgs.length > 0) {
            Double[] boxed = new Double[tArgs.length];
            for (int i = 0; i < tArgs.length; i++) {
                boxed[i] = tArgs[i];
            }
            builder.addFloatingPointArguments(boxed);
        }
        if (bArgs.length > 0) {
            builder.addBooleanArguments(bArgs);
        }
        Nd4j.getExecutioner().exec((CustomOp) builder.build());
    }

    private static INDArray[] arrays(INDArray... arrays) {
        return arrays;
    }

    private static INDArray paddings(long[][] pads) {
        int[][] values = new int[pads.length][2];
        for (int d = 0; d < pads.length; d++) {
            values[d][0] = (int) pads[d][0];
            values[d][1] = (int) pads[d][1];
        }
        return Nd4j.createFromArray(values);
    }

    private static INDArray intMatrix(double[][] values) {
        int[][] ints = new int[values.length][];
        for (int r = 0; r < values.length; r++) {
            ints[r] = new int[values[r].length];
            for (int c = 0; c < values[r].length; c++) {
                ints[r][c] = (int) values[r][c];
            }
        }
        return Nd4j.createFromArray(ints);
    }

    /** {@code values} as a {@code type} operand of {@code shape}, laid out as {@code layout} says. */
    private static Placed place(DataType type, long[] shape, double[] values, Layout layout) {
        assertEquals(length(shape), values.length, () -> "values for shape " + Arrays.toString(shape));
        if (layout == Layout.STRIDED_VIEW && shape.length > 0 && values.length > 0) {
            int last = shape.length - 1;
            long[] parentShape = shape.clone();
            parentShape[last] = 2 * shape[last] + 1;
            double background = background(type);
            INDArray parent = host(type, parentShape, constant((int) length(parentShape), background));
            INDArrayIndex[] indices = new INDArrayIndex[shape.length];
            for (int d = 0; d < last; d++) {
                indices[d] = all();
            }
            indices[last] = interval(1, 2, parentShape[last]);
            INDArray view = parent.get(indices);
            assertTrue(view.isView(), "a strided view");
            assertArrayEquals(shape, view.shape(), "strided view shape");
            write(view, values);
            return new Placed(view, parent, background);
        }
        INDArray array = host(type, shape, values);
        if (layout == Layout.DEVICE_NEWEST && values.length > 0) {
            INDArray target = Nd4j.create(type, shape);
            exec(new Assign(array, target));
            return new Placed(target, null, 0);
        }
        return new Placed(array, null, 0);
    }

    /** An output operand holding the background value, laid out as {@code layout} says. */
    private static Placed output(DataType type, long[] shape, Layout layout) {
        return place(type, shape, constant((int) length(shape), background(type)), layout);
    }

    /** A new host-written array. */
    private static INDArray host(DataType type, long[] shape, double[] values) {
        if (shape.length == 0) {
            return Nd4j.scalar(type, values[0]);
        }
        INDArray array = Nd4j.create(type, shape);
        write(array, values);
        return array;
    }

    private static void write(INDArray array, double[] values) {
        long[] shape = array.shape();
        for (int k = 0; k < values.length; k++) {
            array.putScalar(coords(k, shape), values[k]);
        }
    }

    /** The elements of {@code array} in C order. */
    private static double[] read(INDArray array) {
        double[] values = new double[(int) array.length()];
        long[] shape = array.shape();
        for (int k = 0; k < values.length; k++) {
            values[k] = array.rank() == 0 ? array.getDouble(0) : array.getDouble(coords(k, shape));
        }
        return values;
    }

    /** {@code value} as a {@code type} array stores it. */
    private static double roundTrip(DataType type, double value) {
        return host(type, new long[]{1}, new double[]{value}).getDouble(0);
    }

    private static double background(DataType type) {
        return type == DataType.BOOL ? 1 : -7;
    }

    private static double tolerance(DataType type) {
        switch (type) {
            case DOUBLE: return 1e-9;
            case FLOAT: return 1e-4;
            case HALF: return 2e-2;
            case BFLOAT16: return 5e-2;
            default: return EXACT;
        }
    }

    private static double[] values(long[] shape, Cell cell) {
        double[] values = new double[(int) length(shape)];
        for (int k = 0; k < values.length; k++) {
            values[k] = cell.at(k, coords(k, shape));
        }
        return values;
    }

    private static double[] constant(int length, double value) {
        double[] values = new double[length];
        Arrays.fill(values, value);
        return values;
    }

    private static long length(long[] shape) {
        long length = 1;
        for (long extent : shape) {
            length *= extent;
        }
        return length;
    }

    private static long[] coords(long k, long[] shape) {
        long[] c = new long[shape.length];
        for (int d = shape.length - 1; d >= 0; d--) {
            c[d] = shape[d] == 0 ? 0 : k % shape[d];
            k = shape[d] == 0 ? 0 : k / shape[d];
        }
        return c;
    }

    private static long linear(long[] c, long[] shape) {
        long k = 0;
        for (int d = 0; d < shape.length; d++) {
            k = k * shape[d] + c[d];
        }
        return k;
    }

    // ── Assertions ─────────────────────────────────────────────────────────────────────────────────────────────

    private static boolean close(double actual, double expected, double tolerance) {
        if (Double.isNaN(actual) || Double.isNaN(expected)) {
            return Double.isNaN(actual) && Double.isNaN(expected);
        }
        if (actual == expected) {
            return true;
        }
        return Math.abs(actual - expected) <= tolerance * Math.max(1, Math.abs(expected));
    }

    /** {@code array}'s elements in C order are {@code expected}. */
    private static void assertValues(String what, INDArray array, double[] expected, double tolerance) {
        assertEquals(expected.length, array.length(), what + " length");
        double[] actual = read(array);
        StringBuilder wrong = new StringBuilder();
        int count = 0;
        for (int k = 0; k < expected.length; k++) {
            if (!close(actual[k], expected[k], tolerance)) {
                if (count < 8) {
                    wrong.append(String.format(" [%d] %s, expected %s;", k, actual[k], expected[k]));
                }
                count++;
            }
        }
        if (count > 0) {
            fail(what + ": " + count + " wrong elements:" + wrong);
        }
    }

    /**
     * {@code placed} holds {@code expected}, and for a strided view every parent element outside the view (an even
     * position along the last dimension) still holds the background.
     */
    private static void assertPlaced(String what, Placed placed, double[] expected, double tolerance) {
        assertValues(what, placed.array, expected, tolerance);
        if (placed.parent == null) {
            return;
        }
        long[] shape = placed.parent.shape();
        int last = shape.length - 1;
        StringBuilder wrong = new StringBuilder();
        int count = 0;
        for (long k = 0; k < placed.parent.length(); k++) {
            long[] c = coords(k, shape);
            if (c[last] % 2 != 0) {
                continue;
            }
            double got = placed.parent.getDouble(c);
            if (got != placed.background) {
                if (count < 8) {
                    wrong.append(String.format(" %s %s;", Arrays.toString(c), got));
                }
                count++;
            }
        }
        if (count > 0) {
            fail(what + ": " + count + " parent elements outside the view changed from " + placed.background + ":"
                    + wrong);
        }
    }

    /** Integer results compared exactly, as longs (a double cannot hold every 64-bit value). */
    private static void assertLongs(String what, Placed placed, long[] expected) {
        INDArray array = placed.array;
        assertEquals(expected.length, array.length(), what + " length");
        long[] shape = array.shape();
        StringBuilder wrong = new StringBuilder();
        int count = 0;
        for (int k = 0; k < expected.length; k++) {
            long got = array.getLong(coords(k, shape));
            if (got != expected[k]) {
                if (count < 8) {
                    wrong.append(String.format(" [%d] %d, expected %d;", k, got, expected[k]));
                }
                count++;
            }
        }
        if (count > 0) {
            fail(what + ": " + count + " wrong elements:" + wrong);
        }
        if (placed.parent != null) {
            long[] parentShape = placed.parent.shape();
            for (long k = 0; k < placed.parent.length(); k++) {
                long[] c = coords(k, parentShape);
                if (c[c.length - 1] % 2 == 0) {
                    assertEquals((long) placed.background, placed.parent.getLong(c),
                            () -> what + ": parent element " + Arrays.toString(c) + " outside the view changed");
                }
            }
        }
    }

    private void assertNoNativeError(String call) {
        int code = ops.lastErrorCode();
        String message = ops.lastErrorMessage();
        ops.clearLastError();
        assertEquals(0, code, () -> call + " failed: " + message);
    }

    // ── Case and device bookkeeping ────────────────────────────────────────────────────────────────────────────

    /** Runs one case, recording a failure instead of stopping the test. */
    private void check(String name, Executable body) {
        cases++;
        try {
            body.execute();
        } catch (VirtualMachineError e) {
            throw e;
        } catch (Throwable t) {
            clearLastErrorOnEveryDevice();
            String message = String.valueOf(t.getMessage());
            if (message.length() > 400) {
                message = message.substring(0, 400) + "...";
            }
            failures.add(name + ": " + (t instanceof AssertionError ? "" : t.getClass().getSimpleName() + ": ")
                    + message);
        }
    }

    /**
     * Runs {@code body} on one thread under a timeout, starting and ending on the device that was current when the
     * test began, then fails with every failed case.
     */
    private void run(Executable body) {
        int home = homeDevice;
        assertTimeoutPreemptively(TIMEOUT, () -> {
            try {
                useDevice(home);
                body.execute();
            } finally {
                clearLastErrorOnEveryDevice();
                useDevice(home);
            }
        });
        if (!failures.isEmpty()) {
            fail(failures.size() + " of " + cases + " cases failed:\n" + String.join("\n", failures)
                    + (fp64SkippedDevices.isEmpty() ? "" : "\n(DOUBLE and f64-evaluated cases skipped on Vulkan devices "
                    + fp64SkippedDevices + ": shaderFloat64/shaderInt64 not enabled)")
                    + (int64SkippedDevices.isEmpty() ? "" : "\n(INT64 cases unavailable on Vulkan devices "
                    + int64SkippedDevices + ": shaderInt64 not enabled)"));
        }
    }

    /**
     * {@code types} for a case run on {@code device}: DOUBLE needs shaderFloat64 and shaderInt64 enabled on the
     * device's logical device, so it is dropped (and the device recorded) when the probe reports 0 - an honest
     * hardware-capability skip. A probe failure (-1) fails the test.
     */
    private DataType[] admitted(int device, DataType... types) {
        final boolean fp64 = VulkanTestDevices.isFp64Enabled(ops, device);
        final int int64Probe = ops.vulkanIsInt64Supported(device);
        assertTrue(int64Probe == 0 || int64Probe == 1,
                "shaderInt64 capability probe failed for device " + device + ": " + int64Probe);
        List<DataType> kept = new ArrayList<>(types.length);
        for (DataType type : types) {
            if (VulkanTestDevices.requiresFp64(type) && !fp64) {
                fp64SkippedDevices.add(device);
            } else if (type == DataType.LONG && int64Probe == 0) {
                int64SkippedDevices.add(device);
            } else {
                kept.add(type);
            }
        }
        return kept.toArray(new DataType[0]);
    }

    /** Runs {@code body} once per device with that device current, then makes the test's home device current. */
    private void forEachDevice(IntConsumer body) {
        for (int device = 0; device < ops.getAvailableDevices(); device++) {
            useDevice(device);
            try {
                body.accept(device);
            } finally {
                useDevice(homeDevice);
            }
        }
    }

    /** Moves both ND4J's thread affinity and the native current device. */
    private void useDevice(int device) {
        Nd4j.getAffinityManager().setDeviceForCurrentThread(device);
        assertEquals(1, ops.setDevice(device), () -> "setDevice(" + device + "): " + ops.lastErrorMessage());
    }

    private void clearLastErrorOnEveryDevice() {
        int previous = ops.getDevice();
        try {
            for (int device = 0; device < ops.getAvailableDevices(); device++) {
                ops.setDevice(device);
                ops.clearLastError();
            }
        } finally {
            ops.setDevice(previous);
        }
    }
}
