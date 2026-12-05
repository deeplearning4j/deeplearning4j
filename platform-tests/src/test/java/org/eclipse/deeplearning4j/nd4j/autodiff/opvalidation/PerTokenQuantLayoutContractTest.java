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

package org.eclipse.deeplearning4j.nd4j.autodiff.opvalidation;

import org.junit.jupiter.api.Tag;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.common.tests.tags.NativeTag;
import org.nd4j.common.tests.tags.TagNames;
import org.nd4j.linalg.BaseNd4jTestWithBackends;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.api.ops.impl.transforms.custom.Fp8Dequantize;
import org.nd4j.linalg.api.ops.impl.transforms.custom.Fp8Quantize;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.factory.Nd4jBackend;
import org.nd4j.linalg.indexing.NDArrayIndex;

import java.util.Random;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.fail;

/**
 * The per-token quantization helpers behind fp8_quantize (modes 1 and 2: perTokenQuantFp8, perTokenGroupQuant) and
 * fp8_dequantize (perTokenDequantFp8) address every operand through its own strides: the input, the codes, the output
 * and the scales may each be C-order, F-order, a transpose, an offset or sliced view of a larger array, or a stepped slice.
 *
 * They used to read and write {@code row * hiddenDim + column} of the buffer, the address of a dense C-order matrix, and
 * to take the scales as a dense vector: an F-order or sliced input was quantized as the wrong elements (the junk
 * surrounding a slice included), a stepped output was written into its parent's neighbours.
 *
 * Every layout of one logical matrix must give bit-identical codes, scales and dequantized values to the dense C-order
 * run of the same op; the dense run itself is pinned to hand-derived E4M3 codes (rows whose absolute maximum makes the scale
 * a power of two, so x / scale is exactly representable) and to an independent decoder. The caller-provided outputs are
 * views inside sentinel-filled parents: the target region must hold the result and everything around it the sentinel.
 */
@NativeTag
@Tag(TagNames.SAMEDIFF)
public class PerTokenQuantLayoutContractTest extends BaseNd4jTestWithBackends {

    private static final int TOKENS = 5;
    /** 12 columns: groups of 5, 5 and 2 elements (a ragged last group). */
    private static final int HIDDEN = 12;
    private static final int GROUP_SIZE = 5;
    private static final int GROUPS = (HIDDEN + GROUP_SIZE - 1) / GROUP_SIZE;

    private static final DataType[] FLOAT_TYPES = {DataType.FLOAT, DataType.DOUBLE, DataType.HALF, DataType.BFLOAT16};
    private static final int[] FORMATS = {Fp8Quantize.FORMAT_E4M3, Fp8Quantize.FORMAT_E5M2};

    /** What the elements of a parent outside the view hold: neither a plausible activation nor a valid scale. */
    private static final double JUNK = 777.0;
    private static final double INT8_JUNK = 33.0;
    /** What an output parent holds before the op runs: any element of it that changes was written by mistake. */
    private static final double CODE_SENTINEL = 85.0;
    private static final double FLOAT_SENTINEL = -7.5;

    /** How a [rows, columns] operand sits in memory. */
    private enum Layout {
        /** Dense C-order. */
        C_ORDER,
        /** Dense F-order. */
        F_ORDER,
        /** The transpose of a dense [columns, rows] C array: F-contiguous, and a view. */
        TRANSPOSE,
        /** Rows 2.. of a taller parent: a nonzero base offset. */
        ROW_SLICE,
        /** Columns 3.. of a wider parent: a row stride longer than the row, and a base offset. */
        COLUMN_SLICE,
        /** Every second column of a parent twice as wide. */
        STEPPED_COLUMNS,
        /** Every second row, from the second, of a parent twice as tall. */
        STEPPED_ROWS,
        /** Every second row and every third column, from an offset. */
        STEPPED_BOTH,
        /** The transpose of a slice of a larger [columns + 2, rows + 3] parent. */
        TRANSPOSED_SLICE
    }

    /** How a vector of per-token scales (one per row) sits in memory. */
    private enum VectorLayout {
        /** A dense [n] vector. */
        DENSE,
        /** Every third element, from the second, of a [3n + 1] parent: stride 3, offset 1 (a column of a 3-wide matrix). */
        STRIDE_3,
        /** Every second element, from the second, of a [2n + 1] parent. */
        STEPPED,
        /** An [n, 1] column vector inside an [n + 2, 1] parent. */
        COLUMN_VECTOR,
        /** A [1, n] row vector inside a [3, n + 2] parent. */
        ROW_VECTOR
    }

    // ------------------------------------------------------------------------------------------------------------
    // Layouts
    // ------------------------------------------------------------------------------------------------------------

    private static long[] parentShape(Layout layout, long rows, long cols) {
        switch (layout) {
            case C_ORDER:
            case F_ORDER:
                return new long[]{rows, cols};
            case TRANSPOSE:
                return new long[]{cols, rows};
            case ROW_SLICE:
                return new long[]{rows + 4, cols};
            case COLUMN_SLICE:
                return new long[]{rows, cols + 7};
            case STEPPED_COLUMNS:
                return new long[]{rows, 2 * cols};
            case STEPPED_ROWS:
                return new long[]{2 * rows + 1, cols};
            case STEPPED_BOTH:
                return new long[]{2 * rows + 1, 3 * cols + 2};
            case TRANSPOSED_SLICE:
                return new long[]{cols + 2, rows + 3};
            default:
                throw new IllegalArgumentException("unknown layout " + layout);
        }
    }

    /** The [rows, cols] view of {@code parent} (shaped as parentShape) that the layout names. */
    private static INDArray viewOf(Layout layout, INDArray parent, long rows, long cols) {
        switch (layout) {
            case C_ORDER:
            case F_ORDER:
                return parent;
            case TRANSPOSE:
                return parent.transpose();
            case ROW_SLICE:
                return parent.get(NDArrayIndex.interval(2, 2 + rows), NDArrayIndex.all());
            case COLUMN_SLICE:
                return parent.get(NDArrayIndex.all(), NDArrayIndex.interval(3, 3 + cols));
            case STEPPED_COLUMNS:
                return parent.get(NDArrayIndex.all(), NDArrayIndex.interval(0, 2, 2 * cols));
            case STEPPED_ROWS:
                return parent.get(NDArrayIndex.interval(1, 2, 2 * rows + 1), NDArrayIndex.all());
            case STEPPED_BOTH:
                return parent.get(NDArrayIndex.interval(1, 2, 2 * rows + 1), NDArrayIndex.interval(2, 3, 3 * cols + 2));
            case TRANSPOSED_SLICE:
                return parent.get(NDArrayIndex.interval(1, 1 + cols), NDArrayIndex.interval(2, 2 + rows)).transpose();
            default:
                throw new IllegalArgumentException("unknown layout " + layout);
        }
    }

    /** A parent of {@code type} for the layout, every element {@code fill}. */
    private static INDArray parentOf(Layout layout, DataType type, double fill, long rows, long cols) {
        INDArray parent = Nd4j.create(type, parentShape(layout, rows, cols), layout == Layout.F_ORDER ? 'f' : 'c');
        parent.assign(fill);
        return parent;
    }

    /**
     * An array of {@code logical}'s type, shape and values laid out as {@code layout}: a view into a parent whose
     * other elements hold {@code junk}.
     */
    private static INDArray embed(Layout layout, INDArray logical, double junk) {
        final long rows = logical.size(0);
        final long cols = logical.size(1);
        final INDArray view = viewOf(layout, parentOf(layout, logical.dataType(), junk, rows, cols), rows, cols);
        view.assign(logical);
        assertArrayEquals(new long[]{rows, cols}, view.shape(), layout + " shape");
        assertArrayEquals(doubles(logical), doubles(view), layout + " holds the logical values");
        return view;
    }

    private static long[] vectorParentShape(VectorLayout layout, long n) {
        switch (layout) {
            case DENSE:
                return new long[]{n};
            case STRIDE_3:
                return new long[]{3 * n + 1};
            case STEPPED:
                return new long[]{2 * n + 1};
            case COLUMN_VECTOR:
                return new long[]{n + 2, 1};
            case ROW_VECTOR:
                return new long[]{3, n + 2};
            default:
                throw new IllegalArgumentException("unknown layout " + layout);
        }
    }

    private static INDArray vectorViewOf(VectorLayout layout, INDArray parent, long n) {
        switch (layout) {
            case DENSE:
                return parent;
            case STRIDE_3:
                return parent.get(NDArrayIndex.interval(1, 3, 3 * n + 1));
            case STEPPED:
                return parent.get(NDArrayIndex.interval(1, 2, 2 * n + 1));
            case COLUMN_VECTOR:
                return parent.get(NDArrayIndex.interval(1, 1 + n), NDArrayIndex.all());
            case ROW_VECTOR:
                return parent.get(NDArrayIndex.interval(1, 2), NDArrayIndex.interval(1, 1 + n));
            default:
                throw new IllegalArgumentException("unknown layout " + layout);
        }
    }

    private static INDArray embedVector(VectorLayout layout, INDArray scales, double junk) {
        final long n = scales.length();
        final INDArray parent = Nd4j.create(scales.dataType(), vectorParentShape(layout, n));
        parent.assign(junk);
        final INDArray view = vectorViewOf(layout, parent, n);
        view.assign(scales.reshape(view.shape()));
        assertArrayEquals(floats(scales), floats(view), layout + " holds the logical scales");
        return view;
    }

    // ------------------------------------------------------------------------------------------------------------
    // Data and ops
    // ------------------------------------------------------------------------------------------------------------

    /**
     * Rows of every magnitude: Gaussian values scaled by the row's magnitude, the first element exactly +-magnitude, and
     * an all-zero row (its scale is 1). Large enough to be representable in HALF.
     */
    private static INDArray activations(DataType type, long seed) {
        final Random random = new Random(seed);
        final double[] magnitudes = {0.37, 100.0, 0.0, 5000.0, 3.5};
        final double[][] rows = new double[TOKENS][HIDDEN];
        for (int r = 0; r < TOKENS; r++) {
            final double magnitude = magnitudes[r % magnitudes.length];
            if (magnitude == 0.0) {
                continue;       // an all-zero row, every element +0.0: its scale is 1
            }
            for (int c = 0; c < HIDDEN; c++) {
                rows[r][c] = Math.max(-magnitude, Math.min(magnitude, random.nextGaussian() * magnitude / 2.0));
            }
            rows[r][0] = (r & 1) == 0 ? magnitude : -magnitude;
        }
        return Nd4j.createFromArray(rows).castTo(type);
    }

    private static INDArray[] quantize(INDArray input, INDArray codes, INDArray scales, int mode, int format) {
        if (codes == null) {
            return Nd4j.exec(new Fp8Quantize(input, mode, GROUP_SIZE, format));
        }
        return Nd4j.exec(DynamicCustomOp.builder("fp8_quantize")
                .addInputs(input)
                .addOutputs(codes, scales)
                .addIntegerArguments(mode, GROUP_SIZE, format)
                .build());
    }

    private static INDArray[] dequantize(INDArray codes, INDArray scales, INDArray output, int outputType, int format) {
        if (output == null) {
            return Nd4j.exec(new Fp8Dequantize(codes, scales, outputType, format));
        }
        return Nd4j.exec(DynamicCustomOp.builder("fp8_dequantize")
                .addInputs(codes, scales)
                .addOutputs(output)
                .addIntegerArguments(outputType, format)
                .build());
    }

    /** Row-major logical values as doubles, whatever the array's dtype, order, strides or offset. */
    private static double[] doubles(INDArray array) {
        return array.castTo(DataType.DOUBLE).dup('c').data().asDouble();
    }

    /** Row-major logical values as floats, whatever the array's dtype, order, strides or offset. */
    private static float[] floats(INDArray array) {
        return array.castTo(DataType.FLOAT).dup('c').data().asFloat();
    }

    /** Row-major logical bytes of an INT8 array, as unsigned values 0..255. */
    private static int[] bytes(INDArray array) {
        final int[] values = array.castTo(DataType.INT).dup('c').data().asInt();
        for (int i = 0; i < values.length; i++) {
            values[i] &= 0xFF;
        }
        return values;
    }

    private static void assertBytesEqual(String context, int[] expected, int[] actual, int cols) {
        assertEquals(expected.length, actual.length, context + ": number of codes");
        for (int i = 0; i < expected.length; i++) {
            if (expected[i] != actual[i]) {
                fail(String.format("%s: row %d column %d: expected code 0x%02X, got 0x%02X", context, i / cols, i % cols,
                        expected[i], actual[i]));
            }
        }
    }

    /** Bit for bit, except that every NaN equals every other. */
    private static void assertFloatsIdentical(String context, float[] expected, float[] actual) {
        assertEquals(expected.length, actual.length, context + ": number of values");
        for (int i = 0; i < expected.length; i++) {
            final boolean same = Float.isNaN(expected[i]) ? Float.isNaN(actual[i])
                    : Float.floatToRawIntBits(expected[i]) == Float.floatToRawIntBits(actual[i]);
            if (!same) {
                fail(String.format("%s: element %d expected %s (0x%08X), got %s (0x%08X)", context, i, expected[i],
                        Float.floatToRawIntBits(expected[i]), actual[i], Float.floatToRawIntBits(actual[i])));
            }
        }
    }

    private static String describe(Nd4jBackend backend, DataType type, int format, Object what) {
        return backend.getClass().getSimpleName() + " " + type + " " + (format == Fp8Quantize.FORMAT_E4M3 ? "E4M3" : "E5M2")
                + " " + what;
    }

    /** The exact value of a finite FP8 code: sign, exponent and mantissa fields of the given widths. */
    private static double decode(int code, int format) {
        final boolean e4m3 = format == Fp8Quantize.FORMAT_E4M3;
        final int mantissaBits = e4m3 ? 3 : 2;
        final int bias = e4m3 ? 7 : 15;
        final int exponent = (code >> mantissaBits) & ((1 << (e4m3 ? 4 : 5)) - 1);
        final int mantissa = code & ((1 << mantissaBits) - 1);
        final double magnitude = exponent == 0
                ? Math.scalb((double) mantissa, 1 - bias - mantissaBits)
                : Math.scalb((double) ((1 << mantissaBits) | mantissa), exponent - bias - mantissaBits);
        return (code & 0x80) != 0 ? -magnitude : magnitude;
    }

    // ------------------------------------------------------------------------------------------------------------
    // The dense run is right
    // ------------------------------------------------------------------------------------------------------------

    // Rows whose absolute maximum makes the E4M3 scale a power of two (1, 1/2, 4, 1/64) divide every element exactly, so
    // each row has the codes of the first row's values, and the scale is what the absolute maximum names.
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testDenseQuantizationOfExactlyRepresentableRowsGivesTheHandDerivedCodes(Nd4jBackend backend) {
        // 448 (the E4M3 maximum), 1, 2, 0.5, -1, 4, 0, -448, 8, 16, 0.25, -2
        final double[] base = {448.0, 1.0, 2.0, 0.5, -1.0, 4.0, 0.0, -448.0, 8.0, 16.0, 0.25, -2.0};
        final int[] baseCodes = {0x7E, 0x38, 0x40, 0x30, 0xB8, 0x48, 0x00, 0xFE, 0x50, 0x58, 0x28, 0xC0};
        final double[] factors = {1.0, 0.5, 4.0, 1.0 / 64.0};
        final double[][] rows = new double[factors.length + 1][HIDDEN];
        final int[] expectedCodes = new int[(factors.length + 1) * HIDDEN];
        final float[] expectedScales = new float[factors.length + 1];
        for (int r = 0; r < factors.length; r++) {
            for (int c = 0; c < HIDDEN; c++) {
                rows[r][c] = base[c] * factors[r];
                expectedCodes[r * HIDDEN + c] = baseCodes[c];
            }
            expectedScales[r] = (float) factors[r];
        }
        // an all-zero row: scale 1, every code 0
        expectedScales[factors.length] = 1.0f;
        for (DataType type : FLOAT_TYPES) {
            final INDArray input = Nd4j.createFromArray(rows).castTo(type);
            final INDArray[] out = quantize(input, null, null, Fp8Quantize.MODE_PER_TOKEN, Fp8Quantize.FORMAT_E4M3);
            final String context = describe(backend, type, Fp8Quantize.FORMAT_E4M3, "hand-derived rows");
            assertBytesEqual(context, expectedCodes, bytes(out[0]), HIDDEN);
            assertFloatsIdentical(context + " scales", expectedScales, floats(out[1]));
        }
    }

    // fp8_dequantize is decode(code) * scale in FLOAT32, with the independent decoder above.
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testDenseDequantizationDecodesEveryCodeTimesItsScale(Nd4jBackend backend) {
        for (int format : FORMATS) {
            final INDArray quantized = quantize(activations(DataType.FLOAT, 5L), null, null,
                    Fp8Quantize.MODE_PER_TOKEN, format)[0];
            final int[] codes = bytes(quantized);
            final float[] scales = {0.5f, 1.0f, 3.0f, 0.015625f, 2.5f};
            final INDArray out = dequantize(quantized, Nd4j.createFromArray(scales), null, Fp8Dequantize.OUTPUT_FLOAT32,
                    format)[0];
            final float[] expected = new float[codes.length];
            for (int i = 0; i < codes.length; i++) {
                expected[i] = (float) decode(codes[i], format) * scales[i / HIDDEN];
            }
            assertFloatsIdentical(describe(backend, DataType.FLOAT, format, "dequantized"), expected, floats(out));
        }
    }

    // ------------------------------------------------------------------------------------------------------------
    // Every input layout gives the dense result
    // ------------------------------------------------------------------------------------------------------------

    private void assertInputLayoutsMatchTheDenseRun(Nd4jBackend backend, int mode, long[] scalesShape) {
        for (DataType type : FLOAT_TYPES) {
            final INDArray logical = activations(type, 17L + type.ordinal());
            for (int format : FORMATS) {
                final INDArray[] dense = quantize(logical.dup('c'), null, null, mode, format);
                final int[] denseCodes = bytes(dense[0]);
                final float[] denseScales = floats(dense[1]);
                for (Layout layout : Layout.values()) {
                    final String context = describe(backend, type, format, "mode " + mode + " input " + layout);
                    final INDArray[] out = quantize(embed(layout, logical, JUNK), null, null, mode, format);
                    assertEquals(DataType.INT8, out[0].dataType(), context + ": codes are INT8");
                    assertEquals(DataType.FLOAT, out[1].dataType(), context + ": scales are FLOAT32");
                    assertArrayEquals(new long[]{TOKENS, HIDDEN}, out[0].shape(), context + ": codes shape");
                    assertArrayEquals(scalesShape, out[1].shape(), context + ": scales shape");
                    assertBytesEqual(context, denseCodes, bytes(out[0]), HIDDEN);
                    assertFloatsIdentical(context + " scales", denseScales, floats(out[1]));
                }
            }
        }
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testPerTokenQuantizeOfEveryInputLayoutMatchesTheDenseRun(Nd4jBackend backend) {
        assertInputLayoutsMatchTheDenseRun(backend, Fp8Quantize.MODE_PER_TOKEN, new long[]{TOKENS});
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testPerGroupQuantizeOfEveryInputLayoutMatchesTheDenseRun(Nd4jBackend backend) {
        assertInputLayoutsMatchTheDenseRun(backend, Fp8Quantize.MODE_PER_GROUP, new long[]{TOKENS, GROUPS});
    }

    // ------------------------------------------------------------------------------------------------------------
    // Caller-provided output views
    // ------------------------------------------------------------------------------------------------------------

    // The codes (and the scales) are written into views inside sentinel-filled parents: the view holds the dense run's
    // result and every other element of the parent is still the sentinel.
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testQuantizeIntoOutputViewsWritesOnlyTheViews(Nd4jBackend backend) {
        final Layout[] inputLayouts = {Layout.C_ORDER, Layout.STEPPED_BOTH, Layout.TRANSPOSED_SLICE};
        final Layout[] codeLayouts = {Layout.F_ORDER, Layout.TRANSPOSE, Layout.ROW_SLICE, Layout.COLUMN_SLICE,
                Layout.STEPPED_COLUMNS, Layout.STEPPED_BOTH, Layout.TRANSPOSED_SLICE};
        final VectorLayout[] tokenScaleLayouts = {VectorLayout.DENSE, VectorLayout.STRIDE_3, VectorLayout.STEPPED};
        final Layout[] groupScaleLayouts = {Layout.C_ORDER, Layout.F_ORDER, Layout.ROW_SLICE, Layout.STEPPED_BOTH,
                Layout.TRANSPOSED_SLICE};
        for (DataType type : new DataType[]{DataType.FLOAT, DataType.HALF}) {
            final INDArray logical = activations(type, 29L + type.ordinal());
            for (int format : FORMATS) {
                // per token (mode 1)
                final INDArray[] denseToken = quantize(logical.dup('c'), null, null, Fp8Quantize.MODE_PER_TOKEN, format);
                for (int i = 0; i < codeLayouts.length; i++) {
                    final String context = describe(backend, type, format, "per-token codes " + codeLayouts[i] + " scales "
                            + tokenScaleLayouts[i % tokenScaleLayouts.length]);
                    final INDArray codesParent = parentOf(codeLayouts[i], DataType.INT8, CODE_SENTINEL, TOKENS, HIDDEN);
                    final INDArray codesView = viewOf(codeLayouts[i], codesParent, TOKENS, HIDDEN);
                    final VectorLayout scaleLayout = tokenScaleLayouts[i % tokenScaleLayouts.length];
                    final INDArray scalesParent = Nd4j.create(DataType.FLOAT, vectorParentShape(scaleLayout, TOKENS));
                    scalesParent.assign(FLOAT_SENTINEL);
                    final INDArray scalesView = vectorViewOf(scaleLayout, scalesParent, TOKENS);
                    final INDArray expectedCodesParent = codesParent.dup();
                    viewOf(codeLayouts[i], expectedCodesParent, TOKENS, HIDDEN).assign(denseToken[0]);
                    final INDArray expectedScalesParent = scalesParent.dup();
                    vectorViewOf(scaleLayout, expectedScalesParent, TOKENS).assign(denseToken[1]);

                    quantize(embed(inputLayouts[i % inputLayouts.length], logical, JUNK), codesView, scalesView,
                            Fp8Quantize.MODE_PER_TOKEN, format);

                    assertBytesEqual(context + " codes parent", bytes(expectedCodesParent), bytes(codesParent), HIDDEN);
                    assertFloatsIdentical(context + " scales parent", floats(expectedScalesParent), floats(scalesParent));
                }

                // per group (mode 2)
                final INDArray[] denseGroup = quantize(logical.dup('c'), null, null, Fp8Quantize.MODE_PER_GROUP, format);
                for (int i = 0; i < groupScaleLayouts.length; i++) {
                    final String context = describe(backend, type, format, "per-group codes " + codeLayouts[i] + " scales "
                            + groupScaleLayouts[i]);
                    final INDArray codesParent = parentOf(codeLayouts[i], DataType.INT8, CODE_SENTINEL, TOKENS, HIDDEN);
                    final INDArray codesView = viewOf(codeLayouts[i], codesParent, TOKENS, HIDDEN);
                    final INDArray scalesParent = parentOf(groupScaleLayouts[i], DataType.FLOAT, FLOAT_SENTINEL, TOKENS,
                            GROUPS);
                    final INDArray scalesView = viewOf(groupScaleLayouts[i], scalesParent, TOKENS, GROUPS);
                    final INDArray expectedCodesParent = codesParent.dup();
                    viewOf(codeLayouts[i], expectedCodesParent, TOKENS, HIDDEN).assign(denseGroup[0]);
                    final INDArray expectedScalesParent = scalesParent.dup();
                    viewOf(groupScaleLayouts[i], expectedScalesParent, TOKENS, GROUPS).assign(denseGroup[1]);

                    quantize(embed(inputLayouts[i % inputLayouts.length], logical, JUNK), codesView, scalesView,
                            Fp8Quantize.MODE_PER_GROUP, format);

                    assertBytesEqual(context + " codes parent", bytes(expectedCodesParent), bytes(codesParent), HIDDEN);
                    assertFloatsIdentical(context + " scales parent", floats(expectedScalesParent), floats(scalesParent));
                }
            }
        }
    }

    // ------------------------------------------------------------------------------------------------------------
    // Dequantization
    // ------------------------------------------------------------------------------------------------------------

    // The codes in every layout and the per-token scales as a vector in every layout (a strided column, a stepped slice,
    // an [n, 1] and a [1, n] one) dequantize to the dense run's values.
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testDequantizeOfEveryLayoutMatchesTheDenseRun(Nd4jBackend backend) {
        final INDArray activations = activations(DataType.FLOAT, 41L);
        for (int format : FORMATS) {
            final INDArray[] quantized = quantize(activations, null, null, Fp8Quantize.MODE_PER_TOKEN, format);
            final INDArray codes = quantized[0];
            final INDArray scales = quantized[1];
            for (int outputType : new int[]{Fp8Dequantize.OUTPUT_FLOAT32, Fp8Dequantize.OUTPUT_FLOAT16}) {
                final float[] dense = floats(dequantize(codes.dup('c'), scales.dup(), null, outputType, format)[0]);
                for (Layout codesLayout : Layout.values()) {
                    for (VectorLayout scalesLayout : VectorLayout.values()) {
                        final String context = describe(backend, DataType.FLOAT, format, "output type " + outputType
                                + " codes " + codesLayout + " scales " + scalesLayout);
                        final INDArray[] out = dequantize(embed(codesLayout, codes, (double) INT8_JUNK),
                                embedVector(scalesLayout, scales, JUNK), null, outputType, format);
                        assertArrayEquals(new long[]{TOKENS, HIDDEN}, out[0].shape(), context + ": output shape");
                        assertFloatsIdentical(context, dense, floats(out[0]));
                    }
                }
            }
        }
    }

    // One scale for every token ([1]), taken from the middle of a longer vector.
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testDequantizeWithOneScaleFromAnOffsetView(Nd4jBackend backend) {
        for (int format : FORMATS) {
            final INDArray codes = quantize(activations(DataType.FLOAT, 43L), null, null, Fp8Quantize.MODE_PER_TOKEN,
                    format)[0];
            final INDArray parent = Nd4j.createFromArray(new float[]{9.0f, 9.0f, 9.0f, 0.25f, 9.0f, 9.0f});
            final INDArray one = parent.get(NDArrayIndex.interval(3, 4));
            final int[] values = bytes(codes);
            final float[] expected = new float[values.length];
            for (int i = 0; i < values.length; i++) {
                expected[i] = (float) decode(values[i], format) * 0.25f;
            }
            for (Layout codesLayout : new Layout[]{Layout.C_ORDER, Layout.F_ORDER, Layout.STEPPED_BOTH}) {
                final INDArray out = dequantize(embed(codesLayout, codes, (double) INT8_JUNK), one, null,
                        Fp8Dequantize.OUTPUT_FLOAT32, format)[0];
                assertFloatsIdentical(describe(backend, DataType.FLOAT, format, "one scale, codes " + codesLayout), expected,
                        floats(out));
            }
        }
    }

    // The output is a view inside a sentinel-filled parent: the view holds the dense run's values, the rest is untouched.
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testDequantizeIntoAnOutputViewWritesOnlyTheView(Nd4jBackend backend) {
        final INDArray activations = activations(DataType.FLOAT, 47L);
        final Layout[] outputLayouts = {Layout.F_ORDER, Layout.TRANSPOSE, Layout.ROW_SLICE, Layout.COLUMN_SLICE,
                Layout.STEPPED_COLUMNS, Layout.STEPPED_ROWS, Layout.STEPPED_BOTH, Layout.TRANSPOSED_SLICE};
        for (int format : FORMATS) {
            final INDArray[] quantized = quantize(activations, null, null, Fp8Quantize.MODE_PER_TOKEN, format);
            for (int outputType : new int[]{Fp8Dequantize.OUTPUT_FLOAT32, Fp8Dequantize.OUTPUT_FLOAT16}) {
                final DataType outputDataType = outputType == Fp8Dequantize.OUTPUT_FLOAT16 ? DataType.HALF : DataType.FLOAT;
                final INDArray dense = dequantize(quantized[0].dup('c'), quantized[1].dup(), null, outputType, format)[0];
                for (int i = 0; i < outputLayouts.length; i++) {
                    final Layout outputLayout = outputLayouts[i];
                    final String context = describe(backend, outputDataType, format, "output " + outputLayout);
                    final INDArray parent = parentOf(outputLayout, outputDataType, FLOAT_SENTINEL, TOKENS, HIDDEN);
                    final INDArray view = viewOf(outputLayout, parent, TOKENS, HIDDEN);
                    final INDArray expectedParent = parent.dup();
                    viewOf(outputLayout, expectedParent, TOKENS, HIDDEN).assign(dense);

                    dequantize(embed(Layout.values()[i % Layout.values().length], quantized[0], (double) INT8_JUNK),
                            embedVector(VectorLayout.values()[i % VectorLayout.values().length], quantized[1], JUNK), view,
                            outputType, format);

                    assertFloatsIdentical(context + " parent", floats(expectedParent), floats(parent));
                }
            }
        }
    }
}
