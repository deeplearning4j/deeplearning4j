/*
 *  ******************************************************************************
 *  *
 *  * This program and the accompanying materials are made available under the
 *  * terms of the Apache License, Version 2.0 which is available at
 *  * https://www.apache.org/licenses/LICENSE-2.0.
 *  *
 *  * See the NOTICE file distributed with this work for additional
 *  * information regarding copyright ownership.
 *  * Unless required by applicable law or agreed to in writing, software
 *  * distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
 *  * WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the
 *  * License for the specific language governing permissions and limitations
 *  * under the License.
 *  *
 *  * SPDX-License-Identifier: Apache-2.0
 *  ******************************************************************************
 */
package org.eclipse.deeplearning4j.nd4j.linalg.mixed;

import org.eclipse.deeplearning4j.nd4j.autodiff.samediff.KernelCatalogComparison;
import org.eclipse.deeplearning4j.nd4j.autodiff.samediff.VendorEdgeContract;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.parallel.Isolated;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.api.ops.impl.transforms.strict.Swish;
import org.nd4j.linalg.factory.Environment;
import org.nd4j.linalg.factory.Nd4j;

import java.util.ArrayList;
import java.util.List;
import java.util.function.Supplier;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * Vendor-engine parity fixtures for the remaining activation-contract shape gaps. Existing vendor-specific tests
 * cover the one-dimensional beta/domain grids; this class adds rank-three SWISH inputs across the admitted
 * ACL/oneDNN/cuDNN artifacts and rank-three/channel-broadcast cases for ACL's current rows.
 *
 * <p>The ACL and oneDNN SWISH kernels are accurate to their declared delegation bound where the sigmoid tail is exact:
 * {@code x > -87 / beta}, zero or normal and finite. Vendor rows always run: no operand element declines a call,
 * including elements outside that tail domain, and the vendor result is held to the bound the native catalog
 * declares for it. cuDNN runs the whole grid as well.
 */
@Isolated("Toggles process-wide helper switch and op timing")
public class VendorActivationContractParityTest {

    private enum Vendor {
        ACL(HelperEngineTiming.ARM, "HAVE_ARMCOMPUTE", true, "acl"),
        ONEDNN(HelperEngineTiming.ONEDNN, "HAVE_ONEDNN", true, "oneDNN"),
        CUDNN(HelperEngineTiming.CUDA, "HAVE_CUDNN", false, null);

        private final String engine;
        private final String buildInfoFlag;
        private final boolean cpu;
        /** The device key the native catalog's delegation lines name this vendor's helper by; null for cuDNN. */
        private final String deviceToken;

        Vendor(String engine, String buildInfoFlag, boolean cpu, String deviceToken) {
            this.engine = engine;
            this.buildInfoFlag = buildInfoFlag;
            this.cpu = cpu;
            this.deviceToken = deviceToken;
        }

        /** The device key the native catalog's {@code COVERAGE_DELEGATION_ULP} lines name this vendor's helper by. */
        private String delegationDevice() {
            return this == CUDNN ? "cudnn_delegation_eager" : deviceToken;
        }
    }

    private static <T> T withHelpers(boolean allowed, Supplier<T> body) {
        Environment environment = Nd4j.getEnvironment();
        boolean previous = environment.helpersAllowed();
        environment.allowHelpers(allowed);
        try {
            return body.get();
        } finally {
            environment.allowHelpers(previous);
        }
    }

    private static boolean vendorCompiledIn(Vendor vendor) {
        return Nd4j.getEnvironment().isCPU() == vendor.cpu
                && Environment.buildInfoDeclares(Nd4j.getBackend().buildInfo(), vendor.buildInfoFlag);
    }

    private static void assumeAclCompiledIn() {
        assumeTrue(Nd4j.getEnvironment().isCPU(), "ACL eager helpers require the CPU artifact");
        assumeTrue(vendorCompiledIn(Vendor.ACL), "HAVE_ARMCOMPUTE is not compiled into this artifact");
    }

    private static INDArray activation(String op, boolean helpers, INDArray input, double... floatingPointArguments) {
        return withHelpers(helpers, () -> {
            if ("swish".equals(op)) {
                INDArray out = input.ulike();
                Swish swish = floatingPointArguments.length > 0
                        ? new Swish(input.dup(), out, floatingPointArguments[0])
                        : new Swish(input.dup(), out);
                return Nd4j.exec(swish).dup();
            }
            DynamicCustomOp.DynamicCustomOpsBuilder builder = DynamicCustomOp.builder(op).addInputs(input);
            if (floatingPointArguments.length > 0) {
                Double[] boxed = new Double[floatingPointArguments.length];
                for (int i = 0; i < floatingPointArguments.length; i++) boxed[i] = floatingPointArguments[i];
                builder.addFloatingPointArguments(boxed);
            }
            return Nd4j.exec(builder.build())[0].dup();
        });
    }

    private static INDArray binary(String op, boolean helpers, INDArray left, INDArray right) {
        return withHelpers(helpers,
                () -> Nd4j.exec(DynamicCustomOp.builder(op).addInputs(left, right).build())[0].dup());
    }

    private static INDArray select(boolean helpers, INDArray condition, INDArray whenTrue, INDArray whenFalse) {
        return withHelpers(helpers, () -> Nd4j.exec(
                DynamicCustomOp.builder("select").addInputs(condition, whenTrue, whenFalse).build())[0].dup());
    }

    private static boolean helperRanOn(Vendor vendor, String op, Runnable body) {
        if ("swish".equals(op)) {
            return HelperEngineTiming.legacyHelperRanOn(vendor.engine, body);
        }
        return HelperEngineTiming.helperRanOn(op, vendor.engine, body);
    }

    /** All three vendors use the same beta contract; each source row gates dtypes separately. */
    static Stream<Arguments> swishCases() {
        return Stream.of(1.0, 1.702, 0.5).flatMap(beta -> Stream.concat(
                Stream.of(Arguments.of(Vendor.ACL, DataType.FLOAT, beta),
                        Arguments.of(Vendor.ONEDNN, DataType.FLOAT, beta)),
                Stream.of(DataType.HALF, DataType.FLOAT, DataType.DOUBLE)
                        .map(type -> Arguments.of(Vendor.CUDNN, type, beta))));
    }

    /** ACL and oneDNN at their one float storage type: the vendors whose sigmoid-tail edge grid the SWISH edge test walks. */
    static Stream<Arguments> swishEdgeCases() {
        return Stream.of(1.0, 1.702, 0.5).flatMap(beta -> Stream.of(
                Arguments.of(Vendor.ACL, beta), Arguments.of(Vendor.ONEDNN, beta)));
    }

    /**
     * The beta matrix is shared across the ACL, oneDNN and cuDNN artifacts. The build-info gate is the only skip
     * condition; when the requested vendor is built, its engine must own execution. Plain CUDA without HAVE_CUDNN
     * is intentionally not treated as the cuDNN classifier. Every vendor runs the whole grid, including the elements
     * outside the sigmoid tail's trusted domain; {@link #swishRunsOnTheVendorForEveryElementOutsideItsDomain} covers
     * those edges one at a time.
     */
    @ParameterizedTest(name = "{0} {1} beta={2} rank-three SWISH")
    @MethodSource("swishCases")
    void parameterizedSwishMatchesNativeOnItsVendorLane(Vendor vendor, DataType type, double beta) {
        assumeTrue(vendorCompiledIn(vendor), vendor + " is not compiled into this selected backend artifact");

        INDArray input = swishInput(type, beta);
        INDArray nativeOutput = activation("swish", false, input, beta);
        assertEquals(type, nativeOutput.dataType(), vendor + " SWISH native output dtype");

        INDArray[] helperOutput = new INDArray[1];
        boolean helperRan = helperRanOn(vendor, "swish",
                () -> helperOutput[0] = activation("swish", true, input, beta));
        assertTrue(helperRan, vendor + " SWISH beta=" + beta + " did not execute on its intended vendor engine");
        assertEquals(type, helperOutput[0].dataType(), vendor + " SWISH helper output dtype");
        // The vendor evaluates the sigmoid tail itself, so the row is held to its one declared delegation bound
        // and to the bit where the catalog declares none.
        KernelCatalogComparison.assertDelegationMatchesNative(vendor.delegationDevice(), "transform_strict/Swish",
                vendor + " SWISH beta=" + beta, new INDArray[]{input}, VendorEdgeContract.CallParams.alpha(beta),
                nativeOutput, helperOutput[0]);
    }

    /**
     * Every element outside the SWISH sigmoid-tail domain of ACL and oneDNN -- the grid's own edges, and NaN and the
     * infinities -- runs on the vendor, wherever it sits among in-domain elements. No element declines the call; the
     * vendor result is held to the delegation bound the native catalog declares for it.
     */
    @ParameterizedTest(name = "{0} beta={1} SWISH elements outside the sigmoid-tail domain run on the vendor")
    @MethodSource("swishEdgeCases")
    void swishRunsOnTheVendorForEveryElementOutsideItsDomain(Vendor vendor, double beta) {
        assumeTrue(vendorCompiledIn(vendor), vendor + " is not compiled into this selected backend artifact");

        OneDnnVendorDomains.Domain domain = OneDnnVendorDomains.swishForward(beta);
        float[] grid = swishGrid(beta);
        float[] inside = OneDnnVendorDomains.within(domain, grid);
        List<Float> edges = new ArrayList<>();
        for (float element : grid) if (!domain.admits(element)) edges.add(element);
        edges.add(Float.NaN);
        edges.add(Float.POSITIVE_INFINITY);
        edges.add(Float.NEGATIVE_INFINITY);
        assertTrue(edges.size() > 3, vendor + " SWISH beta=" + beta + ": the grid holds no element outside the domain");

        for (int i = 0; i < edges.size(); i++) {
            float edge = edges.get(i);
            int at = (i * 5 + 3) % inside.length;
            float[] values = inside.clone();
            values[at] = edge;
            INDArray input = Nd4j.createFromArray(values).reshape(2, 3, 4);
            String what = vendor + " SWISH beta=" + beta + " with " + edge + " at " + at;

            INDArray nativeOutput = activation("swish", false, input, beta);
            INDArray[] vendorOutput = new INDArray[1];
            boolean ran = helperRanOn(vendor, "swish",
                    () -> vendorOutput[0] = activation("swish", true, input, beta));
            assertTrue(ran, what + ": the vendor did not run the call");
            KernelCatalogComparison.assertDelegationMatchesNative(vendor.delegationDevice(), "transform_strict/Swish",
                    what, new INDArray[]{input}, VendorEdgeContract.CallParams.alpha(beta),
                    nativeOutput, vendorOutput[0]);
        }
    }

    /** The grid every SWISH lane is checked on: the sigmoid tail's edges, zero and the subnormals, and the bulk. */
    private static float[] swishGrid(double beta) {
        float tail = (float) (-87.0 / beta);
        return new float[] {
                tail - 1.0f, tail, Math.nextUp(tail), -20.0f, -10.0f / (float) beta, -5.0f / (float) beta,
                -2.5f / (float) beta, -1.0f / (float) beta, -0.5f, -Float.MIN_VALUE, -0.0f, 0.0f,
                Float.MIN_VALUE, 0.5f, 1.0f / (float) beta, 2.5f / (float) beta, 5.0f / (float) beta,
                10.0f / (float) beta, 20.0f, 40.0f, 80.0f, -40.0f, -80.0f, 100.0f
        };
    }

    private static INDArray swishInput(DataType type, double beta) {
        return Nd4j.createFromArray(swishGrid(beta)).reshape(2, 3, 4).castTo(type);
    }

    /**
     * ACL has no HARD_SIGMOID activation function, so hardsigmoid would be two chained NEActivationLayer calls: it
     * has no ACL row and runs natively.
     */
    @Test
    void aclHardSigmoidHasNoRowAndRunsNatively() {
        assumeAclCompiledIn();
        float low = -2.5f;
        float high = 2.5f;
        INDArray input = Nd4j.createFromArray(new float[]{
                -20.0f, -3.0f, Math.nextDown(low), low, Math.nextUp(low), -0.0f,
                0.0f, 0.5f, Math.nextDown(high), high, Math.nextUp(high), 20.0f
        }).reshape(2, 2, 3);

        INDArray nativeOutput = activation("hardsigmoid", false, input);
        INDArray[] helperOutput = new INDArray[1];
        boolean ran = helperRanOn(Vendor.ACL, "hardsigmoid",
                () -> helperOutput[0] = activation("hardsigmoid", true, input));
        assertFalse(ran, "ACL has no hardsigmoid row but its helper ran");
        assertBitExact(nativeOutput, helperOutput[0], "hardsigmoid with helpers on");
    }

    @Test
    void aclPreluMatchesNativeAtSignedZeroAndSubnormalBoundaries() {
        assumeAclCompiledIn();
        float[] inputValues = {
                -2.0f, -1.0f, -Float.MIN_NORMAL, -Float.MIN_VALUE, -0.0f, 0.0f,
                Float.MIN_VALUE, Float.MIN_NORMAL, 0.5f, 1.0f, 2.0f, -0.25f,
                3.0f, -4.0f, 0.125f, -0.125f, 5.0f, -6.0f, 7.0f, -8.0f,
                9.0f, -10.0f, 11.0f, -12.0f
        };
        float[] alphaValues = new float[inputValues.length];
        float[] allowedAlpha = {0.0f, 0.25f, 0.5f, 1.0f, 2.0f};
        for (int i = 0; i < alphaValues.length; i++) alphaValues[i] = allowedAlpha[i % allowedAlpha.length];
        INDArray input = Nd4j.createFromArray(inputValues).reshape(2, 3, 4);
        INDArray alpha = Nd4j.createFromArray(alphaValues).reshape(2, 3, 4);

        INDArray nativeOutput = binary("prelu", false, input, alpha);
        INDArray[] helperOutput = new INDArray[1];
        boolean helperRan = helperRanOn(Vendor.ACL, "prelu",
                () -> helperOutput[0] = binary("prelu", true, input, alpha));
        assertTrue(helperRan, "the built ACL same-shape PReLU row did not execute on the ARM engine");
        assertBitExact(nativeOutput, helperOutput[0], "ACL PReLU signed-zero/subnormal grid");
    }

    @Test
    void aclBiasAddMatchesNativeForFourDimensionalChannelBroadcast() {
        assumeAclCompiledIn();
        float[] inputValues = new float[2 * 3 * 4 * 5];
        for (int i = 0; i < inputValues.length; i++) inputValues[i] = ((i * 37) % 101) * 0.03125f - 1.5f;
        INDArray input = Nd4j.createFromArray(inputValues).reshape(2, 3, 4, 5);
        INDArray bias = Nd4j.createFromArray(new float[]{-0.75f, -0.125f, 0.0f, 0.375f, 1.25f});

        INDArray nativeOutput = binary("biasadd", false, input, bias);
        INDArray[] helperOutput = new INDArray[1];
        boolean helperRan = helperRanOn(Vendor.ACL, "biasadd",
                () -> helperOutput[0] = binary("biasadd", true, input, bias));
        assertTrue(helperRan, "the built ACL channel-broadcast bias_add row did not execute on the ARM engine");
        assertBitExact(nativeOutput, helperOutput[0], "ACL NHWC rank-four bias_add");
    }

    @Test
    void aclSelectMatchesNativeForRankThreeExceptionalValues() {
        assumeAclCompiledIn();
        boolean[] conditionValues = new boolean[24];
        float[] trueValues = new float[24];
        float[] falseValues = new float[24];
        float[] edgeValues = {Float.NaN, -0.0f, 0.0f, Float.POSITIVE_INFINITY, Float.NEGATIVE_INFINITY,
                Float.MIN_VALUE, -Float.MIN_VALUE, Float.MAX_VALUE, -Float.MAX_VALUE, 1.0f, -1.0f, 0.5f};
        for (int i = 0; i < conditionValues.length; i++) {
            conditionValues[i] = (i % 3) != 0;
            trueValues[i] = edgeValues[i % edgeValues.length];
            falseValues[i] = edgeValues[(i + 5) % edgeValues.length];
        }
        INDArray condition = Nd4j.createFromArray(conditionValues).reshape(2, 3, 4);
        INDArray whenTrue = Nd4j.createFromArray(trueValues).reshape(2, 3, 4);
        INDArray whenFalse = Nd4j.createFromArray(falseValues).reshape(2, 3, 4);

        INDArray nativeOutput = select(false, condition, whenTrue, whenFalse);
        INDArray[] helperOutput = new INDArray[1];
        boolean helperRan = helperRanOn(Vendor.ACL, "select",
                () -> helperOutput[0] = select(true, condition, whenTrue, whenFalse));
        assertTrue(helperRan, "the built ACL full-shape select row did not execute on the ARM engine");
        assertBitExact(nativeOutput, helperOutput[0], "ACL rank-three select exceptional values");
    }

    /** Bit-exact in the output's own storage (DOUBLE as doubles): the hub comparison, never a narrowing to FLOAT. */
    private static void assertBitExact(INDArray expected, INDArray actual, String what) {
        KernelCatalogComparison.assertBitExact(what, expected, actual);
    }
}
