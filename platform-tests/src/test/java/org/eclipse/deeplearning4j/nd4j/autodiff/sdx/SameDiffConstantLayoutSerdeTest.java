/*
 * This program and the accompanying materials are made available under the
 * terms of the Apache License, Version 2.0 which is available at
 * https://www.apache.org/licenses/LICENSE-2.0.
 * See the NOTICE file distributed with this work for copyright ownership.
 * SPDX-License-Identifier: Apache-2.0
 */
package org.eclipse.deeplearning4j.nd4j.autodiff.sdx;

import org.bytedeco.javacpp.FloatPointer;
import org.bytedeco.javacpp.LongPointer;
import org.bytedeco.javacpp.Pointer;
import org.junit.jupiter.api.io.TempDir;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.serde.SDZSerializer;
import org.nd4j.common.tests.BaseND4JTest;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.shape.Shape;
import org.nd4j.linalg.api.shape.options.ArrayOptionsHelper;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.nativeblas.NativeOps;
import org.nd4j.nativeblas.OpaqueNDArray;

import java.io.File;
import java.nio.file.Path;
import java.util.Collections;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * A constant's logical values must survive SameDiffSerializer save followed by either
 * loader: the Java SDZ loader and the native SDNB loader (loadModelFromFile).
 *
 * <p>The fixtures are non-view arrays with an explicit storage order, so SameDiff.constant
 * keeps them as given (it only dups views and attached arrays). Sizes pick the inline
 * FlatArray buffer path and the appended-data path (>= 1 MiB).
 *
 * <p>The native check reads every element through the loaded array's own shapeInfo
 * strides, so it holds for any storage order the loader chooses, as long as the logical
 * values are right. It runs on every backend: each native build loads models through the
 * same SDNB loader, and the read is of the host payload that loader fills (no device op
 * has touched the loaded array, so the host copy is authoritative). It covers the loader,
 * not later device uploads.
 */
public class SameDiffConstantLayoutSerdeTest extends BaseND4JTest {

    @TempDir
    Path tempDir;

    @Override
    public long getTimeoutMilliseconds() {
        return 120_000L;
    }

    static Stream<Arguments> layouts() {
        return Stream.of(
                Arguments.of('f', 3L, 5L),     // inline FlatArray buffer
                Arguments.of('f', 512L, 600L), // appended data, 1.2 MB
                Arguments.of('c', 3L, 5L),     // control: inline
                Arguments.of('c', 512L, 600L)  // control: appended
        );
    }

    @ParameterizedTest(name = "order={0}, shape=[{1},{2}]")
    @MethodSource("layouts")
    public void testConstantLogicalValuesSurviveJavaAndNativeLoad(char order, long rows, long cols)
            throws Exception {
        NativeOps api = Nd4j.getNativeOps();

        int n = (int) (rows * cols);
        float[] storage = new float[n];
        for (int i = 0; i < n; i++) {
            storage[i] = i; // distinct and exact in FLOAT (n < 2^24)
        }
        INDArray constantArray = Nd4j.create(storage, new long[]{rows, cols}, order);
        assertEquals(order, constantArray.ordering(), "fixture order");
        assertFalse(constantArray.isView(), "fixture must not be a view (SameDiff.constant would dup it)");
        // Logical values, row-major.
        float[] expected = constantArray.dup('c').data().asFloat();

        SameDiff sd = SameDiff.create();
        SDVariable w = sd.constant("w", constantArray);
        w.add("out", 1.0);
        assertEquals(order, sd.getArrForVarName("w").ordering(),
                "SameDiff.constant must keep the fixture's storage order");

        File bundle = tempDir.resolve("layout-" + order + "-" + rows + "x" + cols + ".sdz").toFile();
        Pointer model = null;
        SameDiff loaded = null;
        try {
            SDZSerializer.save(sd, bundle, false, Collections.emptyMap());

            // Java loader.
            loaded = SDZSerializer.load(bundle, false);
            INDArray javaArray = loaded.getArrForVarName("w");
            assertNotNull(javaArray, "Java load lost the constant");
            assertArrayEquals(new long[]{rows, cols}, javaArray.shape(), "Java shape");
            assertArrayEquals(expected, javaArray.dup('c').data().asFloat(), 0.0f,
                    "Java loader logical values, order=" + order);

            // Native loader.
            model = api.loadModelFromFile(bundle.getAbsolutePath());
            assertNotNull(model, "native loadModelFromFile failed");
            OpaqueNDArray nativeArray = api.getLoadedModelVariable(model, "w");
            assertNotNull(nativeArray, "native load lost the constant");
            LongPointer info = api.getOpaqueNDArrayShapeInfo(nativeArray);
            assertNotNull(info);
            assertEquals(2L, info.get(0), "native rank");
            long[] shapeInfo = new long[8]; // rank * 2 + 4
            info.get(shapeInfo);
            assertArrayEquals(new long[]{rows, cols}, Shape.shape(shapeInfo), "native shape");
            assertEquals(DataType.FLOAT, ArrayOptionsHelper.dataType(Shape.extras(shapeInfo)), "native dtype");
            long[] stride = Shape.stride(shapeInfo);
            long span = (rows - 1) * stride[0] + (cols - 1) * stride[1] + 1;
            assertTrue(span >= n, "native strides do not cover the shape: " + stride[0] + "," + stride[1]);

            Pointer data = api.getOpaqueNDArrayBuffer(nativeArray);
            assertNotNull(data, "native constant has no host storage");
            float[] raw = new float[(int) span];
            new FloatPointer(data).get(raw);
            int mismatches = 0;
            String first = null;
            for (long r = 0; r < rows; r++) {
                for (long c = 0; c < cols; c++) {
                    float actual = raw[(int) (r * stride[0] + c * stride[1])];
                    float want = expected[(int) (r * cols + c)];
                    if (Float.compare(actual, want) != 0) {
                        if (first == null) {
                            first = "[" + r + "," + c + "] expected " + want + " actual " + actual;
                        }
                        mismatches++;
                    }
                }
            }
            assertEquals(0, mismatches, "native loader logical values, order=" + order
                    + ", native strides=[" + stride[0] + "," + stride[1] + "], first mismatch " + first);
        } finally {
            if (model != null) api.freeLoadedModel(model);
            if (loaded != null) loaded.close();
            sd.close();
        }
    }
}
