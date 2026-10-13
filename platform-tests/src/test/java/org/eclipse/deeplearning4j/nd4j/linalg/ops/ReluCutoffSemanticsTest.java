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

import org.junit.jupiter.api.parallel.Isolated;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.EnumSource;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.factory.Environment;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.indexing.NDArrayIndex;

import java.util.ArrayList;
import java.util.List;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * relu and relu6 with a cutoff (generic nn/activations/relu.cpp, relu6.cpp): relu is scalar::RELU(x, c) =
 * x < c ? c : x and relu6 is that clamped by r < 6 ? r : 6, with the cutoff rounded to the input type (relu's
 * defaults to 0, relu6's is required). Both are pure selections: a NaN x stays NaN for relu and gives 6 for relu6,
 * -0 stays -0 at cutoff 0, and a NaN cutoff selects x.
 *
 * The oneDNN helpers (platform/mkldnn/relu.cpp, relu6.cpp) run eltwise_clip and recompute NaN, zero, subnormal and
 * infinite elements natively. Their CHECK admits only a cutoff exact in the storage type that is neither NaN nor
 * subnormal and, for relu, at most FLT_MAX: relu's clip bound FLT_MAX would otherwise turn a +inf cutoff into
 * FLT_MAX for every element. With helpers enabled every result must equal the native op with helpers disabled, bit
 * for bit, and both must equal the selection.
 */
@Isolated("Toggles the process-wide helper switch")
public class ReluCutoffSemanticsTest {

    /** Signed zeros, infinities, NaN, subnormals, the f32 extremes, and values around 0 and 6. */
    private static final float[] VALUES = {
            -0.0f, 0.0f, Float.NEGATIVE_INFINITY, Float.POSITIVE_INFINITY, Float.NaN,
            Float.MIN_VALUE, -Float.MIN_VALUE, 1e-40f, -1e-40f, Float.MIN_NORMAL, -Float.MIN_NORMAL,
            Float.MAX_VALUE, -Float.MAX_VALUE, 1e20f, -3f, -1f, -0.5f, 0.1f, 0.5f, 1f, 2.5f, 5.9f, 6f, 6.5f, 7f};

    /**
     * Cutoffs the helpers admit (signed zeros, normals, infinities except relu's +inf) and ones their CHECK must
     * decline: NaN, a subnormal, values not exact in the storage type, and +inf for relu.
     */
    private static final double[] CUTOFFS = {
            0.0, -0.0, 0.5, -1.0, 7.0, Double.NEGATIVE_INFINITY, Double.POSITIVE_INFINITY, Double.NaN,
            Float.MIN_VALUE, 0.1, Float.MAX_VALUE, Double.MAX_VALUE};

    private static final DataType[] TYPES = {DataType.FLOAT, DataType.HALF, DataType.BFLOAT16};

    enum Activation {
        RELU("relu"), RELU6("relu6");

        final String opName;

        Activation(String opName) {
            this.opName = opName;
        }

        float apply(float x, float cutoff) {
            float relu = x < cutoff ? cutoff : x;
            return this == RELU ? relu : (relu < 6f ? relu : 6f);
        }
    }

    static Stream<Arguments> cases() {
        List<Arguments> cases = new ArrayList<>();
        for (Activation activation : Activation.values())
            for (DataType dataType : TYPES)
                for (double cutoff : CUTOFFS)
                    cases.add(Arguments.of(activation, dataType, cutoff));
        return cases.stream();
    }

    @ParameterizedTest(name = "{0} {1} cutoff {2}")
    @MethodSource("cases")
    public void helperMatchesNativeSelection(Activation activation, DataType dataType, double cutoff) {
        INDArray x = Nd4j.createFromArray(VALUES).castTo(dataType);
        float[] stored = x.toFloatVector();

        float[] helper = run(activation, x, cutoff, true);
        float[] nativeResult = run(activation, x, cutoff, false);
        assertArrayEquals(stored, x.toFloatVector(), 0f, "the input must not be modified");

        float storedCutoff = storedCutoff(cutoff, dataType);
        for (int i = 0; i < stored.length; i++) {
            String what = activation + "(" + stored[i] + ", " + cutoff + ") " + dataType;
            assertSameValue(activation.apply(stored[i], storedCutoff), nativeResult[i], "native " + what);
            assertSameValue(nativeResult[i], helper[i], "helper " + what);
        }
    }

    /** relu without a T argument uses cutoff 0. */
    @ParameterizedTest
    @EnumSource(value = DataType.class, names = {"FLOAT", "HALF", "BFLOAT16"})
    public void reluDefaultCutoffIsZero(DataType dataType) {
        INDArray x = Nd4j.createFromArray(VALUES).castTo(dataType);
        float[] stored = x.toFloatVector();
        float[] helper = run(Activation.RELU, x, null, true);
        float[] nativeResult = run(Activation.RELU, x, null, false);
        for (int i = 0; i < stored.length; i++) {
            String what = "relu(" + stored[i] + ") " + dataType;
            assertSameValue(Activation.RELU.apply(stored[i], 0f), nativeResult[i], "native " + what);
            assertSameValue(nativeResult[i], helper[i], "helper " + what);
        }
    }

    /**
     * The output is the input. The helpers' fix-up re-reads x after the vendor wrote z, so the aliased call must run
     * natively even with helpers enabled.
     */
    @ParameterizedTest
    @EnumSource(Activation.class)
    public void inPlaceMatchesNative(Activation activation) {
        for (double cutoff : new double[]{0.0, 0.5, Double.NEGATIVE_INFINITY}) {
            float[] expected = run(activation, Nd4j.createFromArray(VALUES), cutoff, false);

            INDArray x = Nd4j.createFromArray(VALUES);
            DynamicCustomOp op = DynamicCustomOp.builder(activation.opName).addInputs(x).addOutputs(x)
                    .addFloatingPointArguments(cutoff).build();
            runWithHelpers(true, () -> Nd4j.exec(op));
            float[] actual = x.toFloatVector();
            for (int i = 0; i < VALUES.length; i++)
                assertSameValue(expected[i], actual[i],
                        "in-place " + activation + "(" + VALUES[i] + ", " + cutoff + ")");
        }
    }

    /** A stepped view is not packed, so the helpers decline it and the native op reads it through its strides. */
    @ParameterizedTest
    @EnumSource(Activation.class)
    public void steppedViewInputMatchesSelection(Activation activation) {
        float[] interleaved = new float[2 * VALUES.length];
        for (int i = 0; i < VALUES.length; i++) {
            interleaved[2 * i] = VALUES[i];
            interleaved[2 * i + 1] = 1234f;
        }
        INDArray base = Nd4j.createFromArray(interleaved);
        INDArray view = base.get(NDArrayIndex.interval(0, 2, interleaved.length));
        assertEquals(VALUES.length, view.length());

        for (boolean helpers : new boolean[]{true, false}) {
            float[] actual = run(activation, view, 0.5, helpers);
            for (int i = 0; i < VALUES.length; i++)
                assertSameValue(activation.apply(VALUES[i], 0.5f), actual[i],
                        "view " + activation + "(" + VALUES[i] + ", 0.5) with helpers " + helpers);
        }
    }

    private static float[] run(Activation activation, INDArray x, Double cutoff, boolean helpers) {
        INDArray z = Nd4j.create(x.dataType(), x.length());
        DynamicCustomOp.DynamicCustomOpsBuilder builder =
                DynamicCustomOp.builder(activation.opName).addInputs(x).addOutputs(z);
        if (cutoff != null)
            builder.addFloatingPointArguments(cutoff);
        DynamicCustomOp op = builder.build();
        runWithHelpers(helpers, () -> Nd4j.exec(op));
        return z.toFloatVector();
    }

    /** The cutoff as the native op holds it: rounded to the input type. */
    private static float storedCutoff(double cutoff, DataType dataType) {
        return Nd4j.scalar(cutoff).castTo(dataType).getFloat(0);
    }

    private static void runWithHelpers(boolean helpers, Runnable body) {
        Environment environment = Nd4j.getEnvironment();
        boolean previous = environment.helpersAllowed();
        environment.allowHelpers(helpers);
        try {
            body.run();
        } finally {
            environment.allowHelpers(previous);
        }
    }

    /** Equal, NaN included; a zero must keep its sign. */
    private static void assertSameValue(float expected, float actual, String what) {
        if (Float.isNaN(expected)) {
            assertTrue(Float.isNaN(actual), what + ": expected NaN, got " + actual);
            return;
        }
        assertEquals(Float.floatToIntBits(expected), Float.floatToIntBits(actual),
                what + ": expected " + expected + ", got " + actual);
    }
}
