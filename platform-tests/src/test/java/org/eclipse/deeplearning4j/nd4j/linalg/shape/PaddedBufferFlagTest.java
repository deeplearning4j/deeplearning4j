/* ******************************************************************************
 * Copyright (c) Eclipse Deeplearning4j contributors.
 * This program and the accompanying materials are made available under the
 * terms of the Apache License, Version 2.0 which is available at
 * https://www.apache.org/licenses/LICENSE-2.0.
 * SPDX-License-Identifier: Apache-2.0
 ******************************************************************************/
package org.eclipse.deeplearning4j.nd4j.linalg.shape;

import org.junit.jupiter.api.Tag;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.common.tests.tags.NativeTag;
import org.nd4j.common.tests.tags.TagNames;
import org.nd4j.linalg.BaseNd4jTestWithBackends;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.impl.reduce.bool.IsInf;
import org.nd4j.linalg.api.shape.LongShapeDescriptor;
import org.nd4j.linalg.api.shape.Shape;
import org.nd4j.linalg.api.shape.options.ArrayOptionsHelper;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.factory.Nd4jBackend;

import java.util.HashMap;
import java.util.Map;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * ARRAY_HAS_PADDED_BUFFER and ARRAY_IS_VIEW are distinct flags (the padded flag used to be IS_VIEW's bit 25), and a
 * padded buffer still reaches every native layout reader as "not proven dense".
 *
 * <p>The padded operand is a [3, 4] array over a [3, 7] row-padded allocation: strides {7, 1}, flagged
 * HAS_PADDED_BUFFER only (no view flag, offset 0). Every padding cell holds +Infinity, so any reader that takes a dense
 * {@code x[i]} walk over the first 12 elements reads padding: the sum becomes infinite and IsInf turns true. The
 * scalar walks of reduce_same and reduce_bool choose that dense walk on the view predicate alone, which must therefore
 * keep reading the padded flag after the split. The elementwise add is a value pin, not a discriminator: its
 * contiguity gate also requires shape::strideDescendingCAscendingF, which already rejects strides {7, 1}.
 */
@NativeTag
@Tag(TagNames.NDARRAY_INDEXING)
public class PaddedBufferFlagTest extends BaseNd4jTestWithBackends {

    private static final long ROWS = 3;
    private static final long COLS = 4;
    private static final long PADDED_COLS = 7;
    private static final DataType[] TYPES = {DataType.DOUBLE, DataType.FLOAT, DataType.HALF, DataType.BFLOAT16};

    @Override
    public char ordering() {
        return 'c';
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void paddedBufferAndViewAreDistinctFlags(Nd4jBackend backend) {
        assertEquals(1, Long.bitCount(ArrayOptionsHelper.HAS_PADDED_BUFFER), "HAS_PADDED_BUFFER is one bit");
        assertEquals(1, Long.bitCount(ArrayOptionsHelper.IS_VIEW), "IS_VIEW is one bit");
        assertEquals(0L, ArrayOptionsHelper.HAS_PADDED_BUFFER & ArrayOptionsHelper.IS_VIEW,
                "HAS_PADDED_BUFFER and IS_VIEW must not share a bit");
        long others = ArrayOptionsHelper.IS_VIEW | ArrayOptionsHelper.ARRAY_NEEDS_COPY
                | ArrayOptionsHelper.ARRAY_ELIDED_OUTPUT;
        for (long copyOffset : ArrayOptionsHelper.ARRAY_COPY_OFFSET_INDEXES) others |= copyOffset;
        assertEquals(0L, ArrayOptionsHelper.HAS_PADDED_BUFFER & others,
                "HAS_PADDED_BUFFER shares a bit with another shape flag");
        for (DataType type : TYPES) {
            final INDArray padded = padded(type);
            final long extras = Shape.extras(padded.shapeInfoJava());
            assertTrue((extras & ArrayOptionsHelper.HAS_PADDED_BUFFER) != 0, type + ": the padded flag was lost");
            assertEquals(0L, extras & ArrayOptionsHelper.IS_VIEW, type + ": a padded buffer at offset 0 is not a view");
            assertTrue(ArrayOptionsHelper.isView(padded.shapeInfoJava()),
                    type + ": isView reads both flags, so a padded buffer is not proven dense");
        }
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void paddedBufferOpsWalkTheStrides(Nd4jBackend backend) {
        for (DataType type : TYPES) {
            final INDArray padded = padded(type);
            final INDArray logical = logical(type);
            // 0.5 * (1 + ... + 12): every partial sum is exact in every type above.
            assertEquals(39.0, padded.sumNumber().doubleValue(), 0.0, type + ": sum (reduce_same) read the padding");
            final INDArray anyInf = Nd4j.getExecutioner().exec(new IsInf(padded));
            assertEquals(0.0, anyInf.getDouble(0), 0.0, type + ": IsInf (reduce_bool) read the padding");
            assertEquals(logical.add(logical), padded.add(padded), type + ": add read or wrote the padding");
        }
    }

    /**
     * Both strided-shape constructors (NDArray(shapeInfo, dtype, copyStrides=true) and NDArray(other,
     * copyStrides=true)) size their buffer by the element span the kept strides reach: the native catalog
     * inventory reports one {@code NDARRAY_STRIDED_CTOR_SPAN} line per constructor and dtype for [3, 4] with strides
     * {7, 1} (span 18 elements). Every line must be present, with the byte arithmetic of its own dtype width.
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void stridedConstructorsSizeBySpan(Nd4jBackend backend) {
        final String inventory = Nd4j.getNativeOps().kernelSpecCatalogInventoryReport();
        assertTrue(inventory != null && !inventory.isEmpty(), "kernelSpecCatalogInventoryReport() returned nothing");
        final Pattern line = Pattern.compile(
                "^NDARRAY_STRIDED_CTOR_SPAN (ctor4|ctor7) (\\S+) (\\d+) (\\d+) ([01])$", Pattern.MULTILINE);
        final Map<String, long[]> seen = new HashMap<>();
        final Matcher m = line.matcher(inventory);
        while (m.find()) {
            seen.put(m.group(1) + " " + m.group(2), new long[] {Long.parseLong(m.group(3)), Long.parseLong(m.group(4)),
                    Long.parseLong(m.group(5))});
        }
        // The native dtype names DataTypeUtils::asString writes: FLOAT32 is "FLOAT".
        final Object[][] expected = {{"FLOAT", 4L}, {"DOUBLE", 8L}};
        for (String constructor : new String[] {"ctor7", "ctor4"}) {
            for (Object[] e : expected) {
                final String key = constructor + " " + e[0];
                final long[] values = seen.get(key);
                assertTrue(values != null, "no NDARRAY_STRIDED_CTOR_SPAN line for " + key + " in the inventory");
                assertEquals(18L * (Long) e[1], values[1], key + ": span bytes");
                assertEquals(1L, values[2], key + ": the buffer (" + values[0] + " bytes) is smaller than the span ("
                        + values[1] + " bytes) its strides reach");
            }
        }
    }

    /** The logical values, dense: (r * COLS + c + 1) / 2. */
    private static INDArray logical(DataType type) {
        final double[] values = new double[(int) (ROWS * COLS)];
        for (int i = 0; i < values.length; ++i) values[i] = (i + 1) * 0.5;
        return Nd4j.createFromArray(values).castTo(type).reshape('c', ROWS, COLS);
    }

    /** The same values in a row-padded allocation, every padding cell +Infinity, flagged HAS_PADDED_BUFFER only. */
    private static INDArray padded(DataType type) {
        final double[] storage = new double[(int) (ROWS * PADDED_COLS)];
        for (int r = 0; r < ROWS; ++r) {
            for (int c = 0; c < PADDED_COLS; ++c) {
                storage[(int) (r * PADDED_COLS + c)] = c < COLS ? (r * COLS + c + 1) * 0.5 : Double.POSITIVE_INFINITY;
            }
        }
        final INDArray backing = Nd4j.createFromArray(storage).castTo(type);
        final LongShapeDescriptor descriptor = LongShapeDescriptor.builder()
                .shape(new long[] {ROWS, COLS})
                .stride(new long[] {PADDED_COLS, 1})
                .offset(0)
                .order('c')
                .extras(ArrayOptionsHelper.setOptionBit(0L, type) | ArrayOptionsHelper.HAS_PADDED_BUFFER)
                .build();
        return Nd4j.create(backing.data(), descriptor);
    }
}
