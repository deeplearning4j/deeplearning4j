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

import org.eclipse.deeplearning4j.nd4j.autodiff.samediff.KernelCatalogComparison;
import org.eclipse.deeplearning4j.nd4j.autodiff.samediff.VendorEdgeContract;
import org.eclipse.deeplearning4j.nd4j.linalg.mixed.DelegationHelperProbe;
import org.eclipse.deeplearning4j.nd4j.linalg.mixed.HelperEngineTiming;
import org.junit.jupiter.api.Test;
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
import java.util.Arrays;
import java.util.List;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * relu and relu6 with a cutoff (generic nn/activations/relu.cpp, relu6.cpp): relu is scalar::RELU(x, c) =
 * x < c ? c : x and relu6 is that clamped by r < 6 ? r : 6, with the cutoff rounded to the input type (relu's
 * defaults to 0, relu6's is required). Both are pure selections: a NaN x stays NaN for relu and gives 6 for relu6,
 * -0 stays -0 at cutoff 0, and a NaN cutoff selects x.
 *
 * The oneDNN helpers (the eltwise_relu and eltwise_clamp rows of platform/mkldnn/onednnOps.cpp) admit every call:
 * the vendor runs on NaN, zeros and subnormals too, where its pick rule can differ from the selection. With helpers
 * enabled every result must equal the native op with helpers disabled, bit for bit, and both must equal the
 * selection.
 */
@Isolated("Toggles the process-wide helper switch")
public class ReluCutoffSemanticsTest {

    /** Signed zeros, infinities, NaN, subnormals, the f32 extremes, and values around 0 and 6. */
    private static final float[] VALUES = {
            -0.0f, 0.0f, Float.NEGATIVE_INFINITY, Float.POSITIVE_INFINITY, Float.NaN,
            Float.MIN_VALUE, -Float.MIN_VALUE, 1e-40f, -1e-40f, Float.MIN_NORMAL, -Float.MIN_NORMAL,
            Float.MAX_VALUE, -Float.MAX_VALUE, 1e20f, -3f, -1f, -0.5f, 0.1f, 0.5f, 1f, 2.5f, 5.9f, 6f, 6.5f, 7f};

    /**
     * Cutoffs spanning signed zeros, normals, infinities, NaN, a subnormal and values not exact in the storage type:
     * the helpers run on each, and the result must equal the selection.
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

        INDArray helperArr = runArray(activation, x, cutoff, true);
        INDArray nativeArr = runArray(activation, x, cutoff, false);
        assertArrayEquals(stored, x.toFloatVector(), 0f, "the input must not be modified");

        float[] nativeResult = nativeArr.toFloatVector();
        float[] helper = withVendorEdges(activation, x, cutoff, nativeArr, helperArr,
                "helper " + activation + " " + dataType + " cutoff " + cutoff).toFloatVector();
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
        INDArray helperArr = runArray(Activation.RELU, x, null, true);
        INDArray nativeArr = runArray(Activation.RELU, x, null, false);
        float[] nativeResult = nativeArr.toFloatVector();
        float[] helper = withVendorEdges(Activation.RELU, x, null, nativeArr, helperArr,
                "helper relu " + dataType).toFloatVector();
        for (int i = 0; i < stored.length; i++) {
            String what = "relu(" + stored[i] + ") " + dataType;
            assertSameValue(Activation.RELU.apply(stored[i], 0f), nativeResult[i], "native " + what);
            assertSameValue(nativeResult[i], helper[i], "helper " + what);
        }
    }

    /**
     * The output is the input. The full grid holds NaN, zeros and subnormals; the aliased call runs on the vendor with
     * helpers enabled and must equal native (modulo declared vendor edges).
     */
    @ParameterizedTest
    @EnumSource(Activation.class)
    public void inPlaceMatchesNative(Activation activation) {
        for (double cutoff : new double[]{0.0, 0.5, Double.NEGATIVE_INFINITY}) {
            INDArray baseInput = Nd4j.createFromArray(VALUES);
            INDArray expectedArr = runArray(activation, baseInput, cutoff, false);

            INDArray x = Nd4j.createFromArray(VALUES);
            DynamicCustomOp op = DynamicCustomOp.builder(activation.opName).addInputs(x).addOutputs(x)
                    .addFloatingPointArguments(cutoff).build();
            runWithHelpers(true, () -> Nd4j.exec(op));
            float[] expected = expectedArr.toFloatVector();
            float[] actual = withVendorEdges(activation, baseInput, cutoff, expectedArr, x,
                    "in-place " + activation + " cutoff " + cutoff).toFloatVector();
            for (int i = 0; i < VALUES.length; i++)
                assertSameValue(expected[i], actual[i],
                        "in-place " + activation + "(" + VALUES[i] + ", " + cutoff + ")");
        }
    }

    private static void assumeOneDnn() {
        assumeTrue(Nd4j.getEnvironment().isCPU());
        assumeTrue(Environment.buildInfoDeclares(Nd4j.getBackend().buildInfo(), "HAVE_ONEDNN"),
                "HAVE_ONEDNN is not compiled in");
    }

    /**
     * The grid holds NaN, zeros and subnormals: the oneDNN helper admits the whole call, and the helpers-enabled result
     * matches native modulo declared vendor edges.
     */
    @Test
    public void oneDnnRunsTheEdgeGrid() {
        assumeOneDnn();
        INDArray x = Nd4j.createFromArray(VALUES);
        INDArray[] helperArr = new INDArray[1];
        boolean ran = HelperEngineTiming.helperRanOn("relu", HelperEngineTiming.ONEDNN,
                () -> helperArr[0] = runArray(Activation.RELU, x, null, true));
        assertTrue(ran, "relu: the oneDNN helper must admit a call holding NaN, zeros and subnormals");
        INDArray nativeArr = runArray(Activation.RELU, x, null, false);
        float[] nativeResult = nativeArr.toFloatVector();
        float[] helper = withVendorEdges(Activation.RELU, x, null, nativeArr, helperArr[0],
                "admitted relu edge grid").toFloatVector();
        for (int i = 0; i < VALUES.length; i++)
            assertSameValue(nativeResult[i], helper[i], "admitted relu(" + VALUES[i] + ")");
    }

    /**
     * The normal and infinite inputs, with no zero, subnormal or NaN: the oneDNN helper runs, and the result equals
     * native and the selection bit for bit.
     */
    @Test
    public void oneDnnRunsOnNormalInputs() {
        assumeOneDnn();
        float[] kept = new float[VALUES.length];
        int count = 0;
        for (float v : VALUES)
            if (Math.abs(v) >= Float.MIN_NORMAL) kept[count++] = v;
        float[] inside = Arrays.copyOf(kept, count);
        INDArray x = Nd4j.createFromArray(inside);

        float[][] helper = new float[1][];
        boolean ran = HelperEngineTiming.helperRanOn("relu", HelperEngineTiming.ONEDNN,
                () -> helper[0] = run(Activation.RELU, x, null, true));
        assertTrue(ran, "relu: the oneDNN helper must admit a normal or infinite input");
        float[] nativeResult = run(Activation.RELU, x, null, false);
        for (int i = 0; i < inside.length; i++) {
            String what = "relu(" + inside[i] + ")";
            assertSameValue(Activation.RELU.apply(inside[i], 0f), nativeResult[i], "native " + what);
            assertSameValue(nativeResult[i], helper[0][i], "helper " + what);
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

    private static INDArray runArray(Activation activation, INDArray x, Double cutoff, boolean helpers) {
        INDArray z = Nd4j.create(x.dataType(), x.length());
        DynamicCustomOp.DynamicCustomOpsBuilder builder =
                DynamicCustomOp.builder(activation.opName).addInputs(x).addOutputs(z);
        if (cutoff != null)
            builder.addFloatingPointArguments(cutoff);
        DynamicCustomOp op = builder.build();
        runWithHelpers(helpers, () -> Nd4j.exec(op));
        return z;
    }

    private static float[] run(Activation activation, INDArray x, Double cutoff, boolean helpers) {
        return runArray(activation, x, cutoff, helpers).toFloatVector();
    }

    private static INDArray withVendorEdges(Activation activation, INDArray x, Double cutoff,
                                            INDArray nativeOut, INDArray helperOut, String context) {
        if (!Nd4j.getEnvironment().isCPU()
                || !Environment.buildInfoDeclares(Nd4j.getBackend().buildInfo(), "HAVE_ONEDNN")) {
            return helperOut;
        }
        double[] tArgs = cutoff == null ? new double[0] : new double[]{cutoff};
        INDArray[] inputs = new INDArray[]{x};
        return KernelCatalogComparison.withDeclaredVendorEdges("oneDNN", activation.opName, context, inputs,
                VendorEdgeContract.CallParams.ofDeclarableOp(activation.opName, x.dataType(), tArgs, inputs),
                nativeOut, helperOut, null);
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
