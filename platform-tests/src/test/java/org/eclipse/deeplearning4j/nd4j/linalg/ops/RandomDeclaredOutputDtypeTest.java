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

package org.eclipse.deeplearning4j.nd4j.linalg.ops;

import org.junit.jupiter.api.Test;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.factory.Nd4j;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Witness that every declarable random generator executes across all of its declared output
 * {@link DataType}s through {@code D_ARG(0)} (and {@code I_ARG} where declared):
 * <ul>
 *   <li>{@code randomuniform}: all 12 {@code {ALL_FLOATS, ALL_INTS}} via {@code D_ARG(0)} and via
 *       {@code I_ARG(0)} (previously {@code uniform.cpp:47} ignored {@code D_ARG(0)} and hardcoded
 *       {@code FLOAT32}, failing on the 11 non-FLOAT32 dtypes);</li>
 *   <li>{@code random_normal}, {@code random_bernoulli}, {@code random_exponential},
 *       {@code random_gamma}, {@code random_poisson}: all 4 {@code {ALL_FLOATS}} via
 *       {@code D_ARG(0)};</li>
 *   <li>{@code random_multinomial}: both {@code {ALL_INDICES}} ({@code INT32}, {@code INT64}) via
 *       {@code D_ARG(0)} and via {@code I_ARG(1)}.</li>
 * </ul>
 */
class RandomDeclaredOutputDtypeTest {

    private static final DataType[] ALL_FLOATS = {
            DataType.FLOAT16, DataType.BFLOAT16, DataType.FLOAT, DataType.DOUBLE
    };

    private static final DataType[] ALL_NUMERIC = {
            DataType.FLOAT16, DataType.BFLOAT16, DataType.FLOAT, DataType.DOUBLE,
            DataType.INT8, DataType.INT16, DataType.INT32, DataType.INT64,
            DataType.UINT8, DataType.UINT16, DataType.UINT32, DataType.UINT64
    };

    private static final DataType[] ALL_INDICES = {
            DataType.INT32, DataType.INT64
    };

    @Test
    void randomUniformHonorsDArg0AcrossAllDeclaredOutputDtypes() {
        long[] expectedShape = {3, 4};
        try (INDArray shape = Nd4j.createFromArray(new int[]{3, 4})) {
            for (DataType dt : ALL_NUMERIC) {
                DynamicCustomOp op = DynamicCustomOp.builder("randomuniform")
                        .addInputs(shape)
                        .addFloatingPointArguments(0.0, 10.0)
                        .build();
                op.addDArgument(dt);
                INDArray[] out = Nd4j.exec(op);
                try {
                    assertEquals(1, out.length, "randomuniform D_ARG=" + dt + " output count");
                    assertEquals(dt, out[0].dataType(), "randomuniform D_ARG=" + dt + " output dtype");
                    assertArrayEquals(expectedShape, out[0].shape(), "randomuniform D_ARG=" + dt + " output shape");
                    for (long i = 0; i < out[0].length(); ++i) {
                        double v = out[0].getDouble(i);
                        assertTrue(Double.isFinite(v) && v >= 0.0 && v <= 10.0,
                                "randomuniform D_ARG=" + dt + " out-of-range value " + v);
                    }
                } finally {
                    for (INDArray arr : out) {
                        if (arr != null) arr.close();
                    }
                }
            }
        }
    }

    @Test
    void randomUniformHonorsIArg0AcrossAllDeclaredOutputDtypes() {
        long[] expectedShape = {2, 5};
        try (INDArray shape = Nd4j.createFromArray(new int[]{2, 5})) {
            for (DataType dt : ALL_NUMERIC) {
                DynamicCustomOp op = DynamicCustomOp.builder("randomuniform")
                        .addInputs(shape)
                        .addIntegerArguments(dt.toInt())
                        .addFloatingPointArguments(1.0, 7.0)
                        .build();
                INDArray[] out = Nd4j.exec(op);
                try {
                    assertEquals(1, out.length, "randomuniform I_ARG=" + dt + " output count");
                    assertEquals(dt, out[0].dataType(), "randomuniform I_ARG=" + dt + " output dtype");
                    assertArrayEquals(expectedShape, out[0].shape(), "randomuniform I_ARG=" + dt + " output shape");
                    for (long i = 0; i < out[0].length(); ++i) {
                        double v = out[0].getDouble(i);
                        assertTrue(Double.isFinite(v) && v >= 1.0 && v <= 7.0,
                                "randomuniform I_ARG=" + dt + " out-of-range value " + v);
                    }
                } finally {
                    for (INDArray arr : out) {
                        if (arr != null) arr.close();
                    }
                }
            }
        }
    }

    @Test
    void floatRandomGeneratorsHonorDArg0AcrossAllDeclaredFloatDtypes() {
        long[] expectedShape = {2, 4};
        try (INDArray shape = Nd4j.createFromArray(new int[]{2, 4})) {
            for (DataType dt : ALL_FLOATS) {
                assertSingleFloatGenerator("random_normal", shape, new double[]{0.0, 1.0}, dt, expectedShape);
                assertSingleFloatGenerator("random_bernoulli", shape, new double[]{0.5}, dt, expectedShape);
                assertSingleFloatGenerator("random_exponential", shape, new double[]{1.0}, dt, expectedShape);
            }
        }
    }

    @Test
    void randomGammaAndPoissonHonorDArg0AcrossAllDeclaredFloatDtypes() {
        long[] expectedShape = {2, 3};
        try (INDArray shape = Nd4j.createFromArray(new int[]{2});
             INDArray param = Nd4j.createFromArray(new float[]{1.5f, 2.0f, 2.5f})) {
            for (DataType dt : ALL_FLOATS) {
                for (String opName : new String[]{"random_gamma", "random_poisson"}) {
                    DynamicCustomOp op = DynamicCustomOp.builder(opName)
                            .addInputs(shape, param)
                            .build();
                    op.addDArgument(dt);
                    INDArray[] out = Nd4j.exec(op);
                    try {
                        assertEquals(1, out.length, opName + " D_ARG=" + dt + " output count");
                        assertEquals(dt, out[0].dataType(), opName + " D_ARG=" + dt + " output dtype");
                        assertArrayEquals(expectedShape, out[0].shape(), opName + " D_ARG=" + dt + " output shape");
                    } finally {
                        for (INDArray arr : out) {
                            if (arr != null) arr.close();
                        }
                    }
                }
            }
        }
    }

    @Test
    void randomMultinomialHonorsDArg0AndIArg1AcrossAllDeclaredIndexDtypes() {
        // multinomial.cpp:68-71 & :99-103: I_ARG(0) is dimC (batch axis; default rank - 1 = 1);
        // dimA = (dimC == 0 ? 1 : 0) is the class axis, replaced by numSamples in the output shape.
        long[] shapeDimC0 = {2, 4};
        long[] shapeDefaultDimC1 = {4, 3};
        try (INDArray logits = Nd4j.create(new float[][]{{0.1f, 0.2f, 0.7f}, {0.5f, 0.3f, 0.2f}});
             INDArray numSamples = Nd4j.scalar(4)) {
            for (DataType dt : ALL_INDICES) {
                DynamicCustomOp byDArgNoIArgs = DynamicCustomOp.builder("random_multinomial")
                        .addInputs(logits, numSamples)
                        .build();
                byDArgNoIArgs.addDArgument(dt);
                assertMultinomialOutput(byDArgNoIArgs, dt, shapeDefaultDimC1, 2, "D_ARG(default dimC=1)");

                DynamicCustomOp byDArgDimC0 = DynamicCustomOp.builder("random_multinomial")
                        .addInputs(logits, numSamples)
                        .addIntegerArguments(0)
                        .build();
                byDArgDimC0.addDArgument(dt);
                assertMultinomialOutput(byDArgDimC0, dt, shapeDimC0, 3, "D_ARG(dimC=0)");

                DynamicCustomOp byIArg = DynamicCustomOp.builder("random_multinomial")
                        .addInputs(logits, numSamples)
                        .addIntegerArguments(0, dt.toInt())
                        .build();
                assertMultinomialOutput(byIArg, dt, shapeDimC0, 3, "I_ARG(dimC=0)");
            }
        }
    }

    private static void assertSingleFloatGenerator(String opName, INDArray shape, double[] tArgs,
                                                   DataType dt, long[] expectedShape) {
        DynamicCustomOp op = DynamicCustomOp.builder(opName)
                .addInputs(shape)
                .build();
        op.addTArgument(tArgs);
        op.addDArgument(dt);
        INDArray[] out = Nd4j.exec(op);
        try {
            assertEquals(1, out.length, opName + " D_ARG=" + dt + " output count");
            assertEquals(dt, out[0].dataType(), opName + " D_ARG=" + dt + " output dtype");
            assertArrayEquals(expectedShape, out[0].shape(), opName + " D_ARG=" + dt + " output shape");
        } finally {
            for (INDArray arr : out) {
                if (arr != null) arr.close();
            }
        }
    }

    private static void assertMultinomialOutput(DynamicCustomOp op, DataType dt, long[] expectedShape,
                                                int numClasses, String mode) {
        INDArray[] out = Nd4j.exec(op);
        try {
            assertEquals(1, out.length, "random_multinomial " + mode + "=" + dt + " output count");
            assertEquals(dt, out[0].dataType(), "random_multinomial " + mode + "=" + dt + " output dtype");
            assertArrayEquals(expectedShape, out[0].shape(), "random_multinomial " + mode + "=" + dt + " output shape");
            for (long i = 0; i < out[0].length(); ++i) {
                long cls = out[0].getLong(i);
                assertTrue(cls >= 0 && cls < numClasses,
                        "random_multinomial " + mode + "=" + dt + " class index out of range: " + cls);
            }
        } finally {
            for (INDArray arr : out) {
                if (arr != null) arr.close();
            }
        }
    }
}
