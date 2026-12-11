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
 *  *  SPDX-License-Identifier: Apache-2.0
 *  *****************************************************************************
 */
package org.nd4j.autodiff.samediff.dsp;

import com.google.gson.JsonElement;
import com.google.gson.JsonObject;
import com.google.gson.JsonParser;
import org.eclipse.deeplearning4j.nd4j.autodiff.samediff.MatmulContractionBound;
import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.EnumSource;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.execution.BackendPlanManager;
import org.nd4j.autodiff.samediff.execution.DspHandle;
import org.nd4j.autodiff.samediff.execution.GraphExecutionMode;
import org.nd4j.autodiff.samediff.internal.InferenceSession;
import org.nd4j.linalg.api.blas.params.MMulTranspose;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.impl.reduce.Mmul;
import org.nd4j.linalg.factory.Nd4j;

import java.util.ArrayList;
import java.util.HashSet;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * OpenVINO lowers a GEMM from the shared MatmulContract. Its transposes, transZ and alpha are
 * part of the contract ({@code kernelspec::describeMatmulContract}): transZ contracts input 1
 * against input 0 with each transpose negated, and alpha scales the accumulator in the epilogue
 * before the one store, as MmulHelper does. Those GEMMs are compiled by OpenVINO, alone or fused
 * with their neighbours, and match helpers-off eager native within the dot-product error bound
 * of two summation orders. SERIAL_FMA's serial K order is outside every vendor contraction
 * ({@code kernelspec::matmulArgumentsReason}), so OpenVINO, a delegation lane (ADR-0184), declines
 * that GEMM and, hosting no native region, refuses every range that holds it: no segment OpenVINO owns
 * lists it, a pin of its segment is refused with the serial K order as the reason, and the plan runs it as
 * the native op. Its result is native's own, bit for bit. Beta is admitted, via
 * {@code kernelspec::MatmulLaneCapabilities::EVALUATES_EPILOGUE}: this lane's emission
 * ({@code emitOpenVinoContract}) already walks the contract's full scalars vector and program
 * generically, so {@code matmulArgumentsReason}/{@code describeMatmulContract} admit a nonzero beta
 * instead of declining it, and the epilogue folds beta's term in as the exact constant beta*0.0 the
 * contract computes (see {@link Case#expectNaN()}). CPU/native backend only.
 */
@Tag("dsp")
class DspOpenVinoMatmulArgumentsTest {

    private static final int M = 8;
    private static final int K = 16;
    private static final int N = 6;
    private static final int ITERATIONS = 3;

    private static final String OPENVINO = "OpenVINO";
    /** The pin refusal of the plan's per-segment override (NativeDynamicShapePlan::setSegmentBackendOverride). */
    private static final String PIN_REFUSAL = "does not admit the segment";
    /** matmulArgumentsReason's text for a SERIAL_FMA GEMM on a lane without the SERIAL_K capability. */
    private static final String SERIAL_K_ORDER = "serial K order";

    enum Case {
        SERIAL_FMA_ADD_RELU(true, true, 1.0, false, false, false),
        SERIAL_FMA_ALONE(false, true, 1.0, false, false, false),
        ALPHA_ADD_RELU(true, false, 2.0, false, false, false),
        ALPHA_ALONE(false, false, 2.0, false, false, false),
        ALPHA_TRANSPOSED_OPERANDS(false, false, -0.5, true, true, false),
        TRANSPOSE_RESULT_ADD_RELU(true, false, 1.0, false, false, true),
        TRANSPOSE_RESULT_ALONE(false, false, 1.0, false, false, true),
        TRANSPOSE_RESULT_TRANSPOSED_LEFT(false, false, 1.0, true, false, true),

        // EVALUATES_EPILOGUE (MatmulContract.h): beta's term is exactly the
        // constant beta*0.0 computed in the output type, because DSP
        // pre-zeroes a beta-reading matmul's framework-allocated output
        // before every execution -- including every one of this test's
        // ITERATIONS replays -- matching eager's own ADR-0131 dense-zeroed
        // allocation. Finite beta (including -0.0, which elides as the exact
        // identity x + -0 == x) therefore perturbs nothing beyond the
        // existing alpha/store rounding contractionBound already accounts
        // for; beta that is NaN or +-inf makes beta*0.0 itself NaN, which
        // then poisons every output element via x + NaN == NaN. Below:
        // beta in {0.5, -1, 2, -0.0, NaN, +inf} x alpha in {1, -0.5} x with
        // and without a fused add+relu consumer.
        BETA_HALF_ALPHA_ONE_ALONE(false, false, 1.0, 0.5, false, false, false),
        BETA_HALF_ALPHA_ONE_ADD_RELU(true, false, 1.0, 0.5, false, false, false),
        BETA_HALF_ALPHA_NEG_HALF_ALONE(false, false, -0.5, 0.5, false, false, false),
        BETA_HALF_ALPHA_NEG_HALF_ADD_RELU(true, false, -0.5, 0.5, false, false, false),

        BETA_NEG1_ALPHA_ONE_ALONE(false, false, 1.0, -1.0, false, false, false),
        BETA_NEG1_ALPHA_ONE_ADD_RELU(true, false, 1.0, -1.0, false, false, false),
        BETA_NEG1_ALPHA_NEG_HALF_ALONE(false, false, -0.5, -1.0, false, false, false),
        BETA_NEG1_ALPHA_NEG_HALF_ADD_RELU(true, false, -0.5, -1.0, false, false, false),

        BETA_2_ALPHA_ONE_ALONE(false, false, 1.0, 2.0, false, false, false),
        BETA_2_ALPHA_ONE_ADD_RELU(true, false, 1.0, 2.0, false, false, false),
        BETA_2_ALPHA_NEG_HALF_ALONE(false, false, -0.5, 2.0, false, false, false),
        BETA_2_ALPHA_NEG_HALF_ADD_RELU(true, false, -0.5, 2.0, false, false, false),

        BETA_NEG_ZERO_ALPHA_ONE_ALONE(false, false, 1.0, -0.0, false, false, false),
        BETA_NEG_ZERO_ALPHA_ONE_ADD_RELU(true, false, 1.0, -0.0, false, false, false),
        BETA_NEG_ZERO_ALPHA_NEG_HALF_ALONE(false, false, -0.5, -0.0, false, false, false),
        BETA_NEG_ZERO_ALPHA_NEG_HALF_ADD_RELU(true, false, -0.5, -0.0, false, false, false),

        BETA_NAN_ALPHA_ONE_ALONE(false, false, 1.0, Double.NaN, false, false, false),
        BETA_NAN_ALPHA_ONE_ADD_RELU(true, false, 1.0, Double.NaN, false, false, false),
        BETA_NAN_ALPHA_NEG_HALF_ALONE(false, false, -0.5, Double.NaN, false, false, false),
        BETA_NAN_ALPHA_NEG_HALF_ADD_RELU(true, false, -0.5, Double.NaN, false, false, false),

        BETA_INF_ALPHA_ONE_ALONE(false, false, 1.0, Double.POSITIVE_INFINITY, false, false, false),
        BETA_INF_ALPHA_ONE_ADD_RELU(true, false, 1.0, Double.POSITIVE_INFINITY, false, false, false),
        BETA_INF_ALPHA_NEG_HALF_ALONE(false, false, -0.5, Double.POSITIVE_INFINITY, false, false, false),
        BETA_INF_ALPHA_NEG_HALF_ADD_RELU(true, false, -0.5, Double.POSITIVE_INFINITY, false, false, false),
        BETA_NEG_INF_ALPHA_ONE_ALONE(false, false, 1.0, Double.NEGATIVE_INFINITY, false, false, false),
        BETA_NEG_INF_ALPHA_ONE_ADD_RELU(true, false, 1.0, Double.NEGATIVE_INFINITY, false, false, false),
        // FLOAT32 beta conversion overflows before beta*zero, despite the DOUBLE argument being finite.
        BETA_OVERFLOW_ALPHA_NEG_HALF_ALONE(false, false, -0.5, Double.MAX_VALUE, false, false, false),
        BETA_OVERFLOW_ALPHA_NEG_HALF_ADD_RELU(true, false, -0.5, Double.MAX_VALUE, false, false, false),
        BETA_NEG_OVERFLOW_ALPHA_ONE_ALONE(false, false, 1.0, -Double.MAX_VALUE, false, false, false),
        BETA_NEG_OVERFLOW_ALPHA_ONE_ADD_RELU(true, false, 1.0, -Double.MAX_VALUE, false, false, false);

        final boolean fused;
        final boolean serialFma;
        final double alpha;
        final double beta;
        final boolean transposeX;
        final boolean transposeY;
        final boolean transposeResult;

        Case(boolean fused, boolean serialFma, double alpha, boolean transposeX, boolean transposeY,
             boolean transposeResult) {
            this(fused, serialFma, alpha, 0.0, transposeX, transposeY, transposeResult);
        }

        Case(boolean fused, boolean serialFma, double alpha, double beta, boolean transposeX, boolean transposeY,
             boolean transposeResult) {
            this.fused = fused;
            this.serialFma = serialFma;
            this.alpha = alpha;
            this.beta = beta;
            this.transposeX = transposeX;
            this.transposeY = transposeY;
            this.transposeResult = transposeResult;
        }

        /**
         * OpenVINO compiles the GEMM from the shared contract; otherwise (SERIAL_FMA) the lane declines it and
         * the native op runs it outside every OpenVINO-owned segment.
         */
        boolean composed() {
            return !serialFma;
        }

        /**
         * beta*0.0 is NaN when beta is NaN or infinite after native's FLOAT32 conversion (IEEE754:
         * 0 x NaN = NaN, 0 x +-inf = NaN); every finite FLOAT32 beta (including -0.0)
         * leaves beta*0.0 a finite signed zero that perturbs nothing. x + NaN ==
         * NaN then poisons the whole output, since the GEMM accumulator is never
         * itself NaN for these finite, well-conditioned operands.
         */
        boolean expectNaN() {
            return !Float.isFinite((float) beta);
        }

        long[] xShape() {
            return transposeX ? new long[]{K, M} : new long[]{M, K};
        }

        long[] yShape() {
            return transposeY ? new long[]{N, K} : new long[]{K, N};
        }

        long[] outputShape() {
            return transposeResult ? new long[]{N, M} : new long[]{M, N};
        }
    }

    private boolean previousHelpers;
    private boolean previousDsp;

    @BeforeEach
    void setUp() {
        previousHelpers = Nd4j.getEnvironment().helpersAllowed();
        previousDsp = InferenceSession.isDynamicShapePlanEnabled();
        Nd4j.getEnvironment().allowHelpers(false);
    }

    @AfterEach
    void tearDown() {
        Nd4j.getEnvironment().allowHelpers(previousHelpers);
        InferenceSession.setDynamicShapePlanEnabled(previousDsp);
    }

    @ParameterizedTest(name = "{0}")
    @EnumSource(Case.class)
    void gemmArgumentsLowerFromTheSharedContract(Case c) {
        String backendName = Nd4j.getBackend().getClass().getName().toLowerCase();
        assumeTrue(backendName.contains("cpu") || backendName.contains("native"),
                "the OpenVINO lane runs on the CPU/native backend");

        Nd4j.getRandom().setSeed(4303);
        Map<String, INDArray> inputs = new LinkedHashMap<>();
        inputs.put("x", Nd4j.rand(DataType.FLOAT, c.xShape()).subi(0.5));
        inputs.put("y", Nd4j.rand(DataType.FLOAT, c.yShape()).subi(0.5));
        if (c.fused) {
            inputs.put("bias", Nd4j.rand(DataType.FLOAT, c.outputShape()).subi(0.5));
        }

        INDArray expected;
        InferenceSession.setDynamicShapePlanEnabled(false);
        try (SameDiff reference = graphFor(c)) {
            expected = reference.output(inputs, "out").get("out").dup();
        }
        assertArrayEquals(c.outputShape(), expected.shape(), c + ": native output shape");
        INDArray bound = c.composed() ? contractionBound(c, inputs) : null;

        InferenceSession.setDynamicShapePlanEnabled(true);
        try (SameDiff sd = graphFor(c)) {
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);
            sd.setGraphExecutionMode(GraphExecutionMode.AUTO);
            for (int iteration = 0; iteration < ITERATIONS; iteration++) {
                INDArray actual = sd.output(inputs, "out").get("out");
                assertEquals(expected.dataType(), actual.dataType(), c + ": output dtype");
                assertArrayEquals(expected.shape(), actual.shape(), c + ": output shape");
                if (c.expectNaN()) {
                    assertNaNMatchesNative(c, iteration, expected, actual);
                } else if (c.composed()) {
                    assertWithinBound(c, iteration, expected, actual, bound);
                } else {
                    assertArrayEquals(bits(expected), bits(actual),
                            c + " iteration " + iteration + ": not bit-exact with native. expected="
                                    + expected + " actual=" + actual);
                }
            }
            assertOpenVinoOwnership(c, sd.dsp());
        }
    }

    @Test
    void betaEpiloguePreservesNativeZeroSignsAcrossReplay() {
        String backendName = Nd4j.getBackend().getClass().getName().toLowerCase();
        assumeTrue(backendName.contains("cpu") || backendName.contains("native"),
                "the OpenVINO lane runs on the CPU/native backend");
        Map<String, INDArray> inputs = new LinkedHashMap<>();
        inputs.put("x", Nd4j.zeros(DataType.FLOAT, M, K));
        inputs.put("y", Nd4j.ones(DataType.FLOAT, K, N));
        for (Case c : new Case[]{Case.BETA_HALF_ALPHA_NEG_HALF_ALONE, Case.BETA_NEG1_ALPHA_NEG_HALF_ALONE}) {
            INDArray expected;
            InferenceSession.setDynamicShapePlanEnabled(false);
            try (SameDiff reference = graphFor(c)) {
                expected = reference.output(inputs, "out").get("out").dup();
            }
            InferenceSession.setDynamicShapePlanEnabled(true);
            try (SameDiff sd = graphFor(c)) {
                sd.setDspAutoCompileEnabled(true);
                sd.setDspNativeAutoCompileEnabled(true);
                sd.setGraphExecutionMode(GraphExecutionMode.AUTO);
                for (int iteration = 0; iteration < ITERATIONS; iteration++) {
                    INDArray actual = sd.output(inputs, "out").get("out");
                    assertEquals(expected.dataType(), actual.dataType(), c + ": output dtype");
                    assertArrayEquals(expected.shape(), actual.shape(), c + ": output shape");
                    assertArrayEquals(bits(expected), bits(actual),
                            c + " iteration " + iteration + ": epilogue changed native signed zero");
                }
                assertOpenVinoOwnership(c, sd.dsp());
            }
        }
    }

    /**
     * A plain (non-serial_fma, no leftPrologue, no passes) GEMM whose right
     * operand's last dim is declared dynamic ({@code -1}, the same idiom
     * {@link org.nd4j.autodiff.samediff.dsp.DspCompilationSealTest#buildDynamicBatchMlp()} uses for
     * a dynamic batch axis) must lower from the shared CONTRACT the same as every fixed-shape case
     * above: ov::op::v0::MatMul (tokenContract) infers its own output shape through a dynamic dim
     * natively, so emitOpenVinoContract declining any dynamic DIM (not just a dynamic RANK) was a
     * feature gap, not a correctness boundary. Run the SAME SameDiff/DspHandle twice with two
     * different concrete lengths bound to that one placeholder dim -- the second call must replay
     * (or legitimately recompile) onto the new extent, never compute on the first call's now-stale
     * extent. K=1 removes summation-order freedom (same trick as
     * {@link #roundedEpilogueDoesNotContractAcrossItsStore}), so native and OpenVINO's results must
     * match bit for bit, not merely within a dot-product bound.
     */
    @Test
    void dynamicRightOperandReplaysAcrossChangedExtent() {
        String backendName = Nd4j.getBackend().getClass().getName().toLowerCase();
        assumeTrue(backendName.contains("cpu") || backendName.contains("native"),
                "the OpenVINO lane runs on the CPU/native backend");

        final int m = 4;
        final int k = 1;
        final int[] lengths = {5, 11};

        Nd4j.getRandom().setSeed(90210);
        INDArray xArr = Nd4j.rand(DataType.FLOAT, m, k).subi(0.5);

        InferenceSession.setDynamicShapePlanEnabled(true);
        try (SameDiff sd = dynamicRightOperandGraph(m, k)) {
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);
            sd.setGraphExecutionMode(GraphExecutionMode.AUTO);
            for (int length : lengths) {
                Nd4j.getRandom().setSeed(90210 + length);
                INDArray yArr = Nd4j.rand(DataType.FLOAT, k, length).subi(0.5);
                Map<String, INDArray> inputs = new LinkedHashMap<>();
                inputs.put("x", xArr);
                inputs.put("y", yArr);

                INDArray expected;
                InferenceSession.setDynamicShapePlanEnabled(false);
                try (SameDiff reference = dynamicRightOperandGraph(m, k)) {
                    expected = reference.output(inputs, "out").get("out").dup();
                }
                InferenceSession.setDynamicShapePlanEnabled(true);

                INDArray actual = sd.output(inputs, "out").get("out");
                assertArrayEquals(new long[]{m, length}, actual.shape(), "length " + length + ": output shape");
                assertArrayEquals(bits(expected), bits(actual),
                        "length " + length + ": OpenVINO's replay with a changed right-operand extent diverged "
                                + "from helpers-off native. expected=" + expected + " actual=" + actual);
            }
            assertOpenVinoOwnership(Case.ALPHA_ALONE, sd.dsp());
        }
    }

    /** x is [m, k] fixed; y is [k, -1] -- only its last (the matmul's N/right-operand) dim is dynamic. */
    private static SameDiff dynamicRightOperandGraph(int m, int k) {
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.FLOAT, m, k);
        SDVariable y = sd.placeHolder("y", DataType.FLOAT, k, -1);
        new Mmul(sd, x, y, 1.0, 0.0, false, false).outputVariable().rename("out");
        sd.setOutputs("out");
        return sd;
    }

    /**
     * A three-op chain -- matmul, then mul_scalar, then add -- where the
     * matmul's right operand has a dynamic last dim must stay inside one OpenVINO-owned segment
     * across replays at two different concrete extents, not just for the matmul (already covered
     * by {@link #dynamicRightOperandReplaysAcrossChangedExtent}) but for its mul_scalar and add
     * neighbours too. This exercises every MAP-token site (frameworkShape / reshapeTo /
     * reshapeInOrder / tokenRead / tokenReshape, and tokenFill's / tokenBelow's broadcast
     * targets) that reads a lane value's shape: none of them may call the throwing
     * ov::Output::get_shape() (which raises ov::Exception from PartialShape::to_shape) on a
     * dynamic OpenVINO partial shape, because OpenVinoGraphBackend's buildIsland
     * catch (ov::Exception) cannot distinguish that lane bug from a genuine OpenVINO refusal and
     * would silently decline the whole segment to oneDNN Graph. K=1 removes summation-order
     * freedom, the same trick
     * {@link #dynamicRightOperandReplaysAcrossChangedExtent} and
     * {@link #roundedEpilogueDoesNotContractAcrossItsStore} use, so native and OpenVINO must
     * match bit for bit here too.
     */
    @Test
    void dynamicChainMatmulMulScalarAddReplaysAcrossChangedExtent() {
        String backendName = Nd4j.getBackend().getClass().getName().toLowerCase();
        assumeTrue(backendName.contains("cpu") || backendName.contains("native"),
                "the OpenVINO lane runs on the CPU/native backend");

        final int m = 4;
        final int k = 1;
        final double scalar = 2.5;
        final int[] lengths = {5, 11};

        Nd4j.getRandom().setSeed(90210);
        INDArray xArr = Nd4j.rand(DataType.FLOAT, m, k).subi(0.5);
        INDArray biasArr = Nd4j.rand(DataType.FLOAT, m, 1).subi(0.5);

        InferenceSession.setDynamicShapePlanEnabled(true);
        try (SameDiff sd = dynamicChainGraph(m, k, scalar)) {
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);
            sd.setGraphExecutionMode(GraphExecutionMode.AUTO);
            for (int length : lengths) {
                Nd4j.getRandom().setSeed(90210 + length);
                INDArray yArr = Nd4j.rand(DataType.FLOAT, k, length).subi(0.5);
                Map<String, INDArray> inputs = new LinkedHashMap<>();
                inputs.put("x", xArr);
                inputs.put("y", yArr);
                inputs.put("bias", biasArr);

                INDArray expected;
                InferenceSession.setDynamicShapePlanEnabled(false);
                try (SameDiff reference = dynamicChainGraph(m, k, scalar)) {
                    expected = reference.output(inputs, "out").get("out").dup();
                }
                InferenceSession.setDynamicShapePlanEnabled(true);

                INDArray actual = sd.output(inputs, "out").get("out");
                assertArrayEquals(new long[]{m, length}, actual.shape(), "length " + length + ": output shape");
                assertArrayEquals(bits(expected), bits(actual),
                        "length " + length + ": OpenVINO's chain replay with a changed right-operand extent "
                                + "diverged from helpers-off native. expected=" + expected + " actual=" + actual);
            }
            assertOpenVinoOwnsChain(sd.dsp());
        }
    }

    /**
     * x is [m, k] fixed, y is [k, -1] (only the matmul's N/right-operand dim is dynamic), bias is
     * [m, 1]. matmul(x, y) -> mul_scalar(., scalar) -> add(., bias), all living on the dynamic
     * [m, -1] extent.
     */
    private static SameDiff dynamicChainGraph(int m, int k, double scalar) {
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.FLOAT, m, k);
        SDVariable y = sd.placeHolder("y", DataType.FLOAT, k, -1);
        SDVariable bias = sd.placeHolder("bias", DataType.FLOAT, m, 1);
        SDVariable matmul = new Mmul(sd, x, y, 1.0, 0.0, false, false).outputVariable();
        matmul.mul(scalar).add(bias).rename("out");
        sd.setOutputs("out");
        return sd;
    }

    /**
     * Unlike {@link #assertOpenVinoOwnership}, which only tracks the matmul, this chain must keep
     * ALL THREE ops -- matmul, mul_scalar and add -- compiled (wasCompiled, not merely
     * isNativeHandled) inside one OpenVINO-owned segment (compiledByBackend contains "OpenVINO").
     * This is the same audit surface {@link #assertOpenVinoOwnership} reads
     * (DspHandle#segmentCompilationAudit: compiledByBackend and
     * operations[{slotIndex, opName, wasCompiled, isNativeHandled, reason}]), generalized to a
     * fixed set of required op names instead of one Case-enum-specific matmul branch.
     */
    private static void assertOpenVinoOwnsChain(DspHandle handle) {
        assertTrue(handle.isCompiled(), "the DSP plan was not compiled");
        StringBuilder audits = new StringBuilder();
        Set<String> compiledByOpenVino = new HashSet<>();
        for (int s = 0; s < handle.numSegments(); s++) {
            String auditJson = handle.segmentCompilationAudit(s);
            if (auditJson == null || auditJson.isEmpty()) continue;
            audits.append(auditJson).append('\n');
            JsonObject audit = new JsonParser().parse(auditJson).getAsJsonObject();
            String backend = audit.has("compiledByBackend") ? audit.get("compiledByBackend").getAsString() : "";
            if (!backend.contains("OpenVINO") || !audit.has("operations")) continue;
            for (JsonElement element : audit.getAsJsonArray("operations")) {
                JsonObject op = element.getAsJsonObject();
                boolean compiled = op.get("wasCompiled").getAsBoolean();
                boolean nativeHandled = op.get("isNativeHandled").getAsBoolean();
                String opName = op.get("opName").getAsString();
                if (compiled && !nativeHandled
                        && ("matmul".equals(opName) || "mul_scalar".equals(opName) || "add".equals(opName))) {
                    compiledByOpenVino.add(opName);
                }
            }
        }
        for (String required : new String[]{"matmul", "mul_scalar", "add"}) {
            assertTrue(compiledByOpenVino.contains(required),
                    "OpenVINO did not keep " + required + " inside its own segment (the shared contract and the "
                            + "MAP lane should express every op in this chain). Audits:\n" + audits);
        }
    }

    /** {@link MatmulContractionBound} for this case; a fused bias is its one separately rounded addend. */
    private static INDArray contractionBound(Case c, Map<String, INDArray> inputs) {
        INDArray[] addends = c.fused ? new INDArray[]{inputs.get("bias")} : new INDArray[0];
        return MatmulContractionBound.bound(inputs.get("x"), inputs.get("y"), c.transposeX, c.transposeY,
                c.transposeResult, c.alpha, MatmulContractionBound.FLOAT_UNIT_ROUNDOFF, addends);
    }

    private static void assertWithinBound(Case c, int iteration, INDArray expected, INDArray actual,
                                          INDArray bound) {
        MatmulContractionBound.assertWithin(c + " iteration " + iteration + " (OpenVINO)", expected, actual, bound);
    }

    /**
     * Every segment's audit (DspHandle#segmentCompilationAudit: compiledByBackend and
     * operations[{slotIndex, opName, wasCompiled, isNativeHandled, reason}]). OpenVINO is a delegation
     * lane (ADR-0184) and hosts no native region, so every operation an OpenVINO-owned segment lists is
     * compiled in it. A composed GEMM is compiled by such a segment, and a fused composed case compiles
     * the matmul's two neighbours beside it. A declined GEMM (SERIAL_FMA) is never listed by an
     * OpenVINO-owned segment: the central range admission refuses every range that holds it, so the plan
     * runs it as the native op (the pin refusal below states why). Whether its neighbours keep an
     * OpenVINO segment is the plan's partitioning, which this test does not decide.
     */
    private static void assertOpenVinoOwnership(Case c, DspHandle handle) {
        assertTrue(handle.isCompiled(), c + ": the DSP plan was not compiled");
        StringBuilder audits = new StringBuilder();
        int openVinoCompiledNeighbours = 0;
        boolean matmulCompiledByOpenVino = false;
        for (int s = 0; s < handle.numSegments(); s++) {
            String auditJson = handle.segmentCompilationAudit(s);
            if (auditJson == null || auditJson.isEmpty()) continue;
            audits.append(auditJson).append('\n');
            JsonObject audit = new JsonParser().parse(auditJson).getAsJsonObject();
            String backend = audit.has("compiledByBackend") ? audit.get("compiledByBackend").getAsString() : "";
            if (!backend.contains(OPENVINO) || !audit.has("operations")) continue;
            for (JsonElement element : audit.getAsJsonArray("operations")) {
                JsonObject op = element.getAsJsonObject();
                String opName = op.get("opName").getAsString();
                assertTrue(op.get("wasCompiled").getAsBoolean() && !op.get("isNativeHandled").getAsBoolean(),
                        c + ": an OpenVINO-owned segment lists " + opName + " as an op it did not compile, which a "
                                + "delegation lane (no native region inside its island) never does: " + op);
                if ("matmul".equals(opName)) {
                    assertTrue(c.composed(),
                            c + ": OpenVINO compiled a GEMM the shared contract does not express: " + op);
                    matmulCompiledByOpenVino = true;
                } else {
                    openVinoCompiledNeighbours++;
                }
            }
        }
        if (c.composed()) {
            assertTrue(matmulCompiledByOpenVino,
                    c + ": no OpenVINO segment compiled the GEMM. Audits:\n" + audits);
            if (c.fused) {
                assertEquals(2, openVinoCompiledNeighbours,
                        c + ": both add and relu must compile beside the GEMM. Audits:\n" + audits);
            }
        } else {
            assertSerialGemmPinRefused(c, handle);
        }
    }

    /**
     * Pins every segment of the plan to OpenVINO (the per-segment override runs the same central range
     * admission an AUTO resolution does, minus profitability floors). The segment holding the SERIAL_FMA
     * GEMM is refused, and the refusal carries the central admission's own reason: the serial K order no
     * vendor contraction keeps. A segment the lane admits is pinned and rebuilt, which ends the plan's use
     * here.
     */
    private static void assertSerialGemmPinRefused(Case c, DspHandle handle) {
        handle.setBackendPriority(OPENVINO);
        List<String> refusals = new ArrayList<>();
        for (int i = 0; i < handle.numSegments(); i++) {
            try {
                BackendPlanManager.setSegmentBackendOverride(handle.getNativePlanHandle(), i, OPENVINO);
                handle.invalidateSegmentCache(i);
            } catch (IllegalStateException refused) {
                refusals.add(String.valueOf(refused.getMessage()));
            }
        }
        assertFalse(refusals.isEmpty(), c + ": no segment pin was refused although the plan holds a GEMM whose "
                + "serial K order no vendor contraction keeps");
        for (String refusal : refusals) {
            assertTrue(refusal.contains(PIN_REFUSAL), c + ": wrong pin refusal: " + refusal);
            assertFalse(refusal.contains("not worth compiling"),
                    c + ": a pinned segment declined on profitability, not on the serial K order: " + refusal);
        }
        assertTrue(refusals.stream().anyMatch(refusal ->
                        refusal.contains(SERIAL_K_ORDER) || refusal.contains("ascending K recurrence")),
                c + ": no pin refusal states the serial K order: " + refusals);
    }

    /**
     * For a beta that is NaN or +-infinity (Case#expectNaN), beta*0.0 is itself NaN (IEEE754), so
     * every output element is poisoned via x + NaN == NaN on both sides -- a raw-bit comparison
     * would be too strict (NaN payloads are not required to match), so this checks isNaN agreement
     * at every position instead, against the same helpers-off native oracle every other case uses.
     */
    private static void assertNaNMatchesNative(Case c, int iteration, INDArray expected, INDArray actual) {
        float[] e = expected.dup().data().asFloat();
        float[] a = actual.dup().data().asFloat();
        for (int i = 0; i < e.length; i++) {
            assertTrue(Float.isNaN(e[i]),
                    c + " iteration " + iteration + " element " + i + ": expected the native oracle itself to be "
                            + "NaN at a beta=" + c.beta + " position, was " + e[i]);
            assertTrue(Float.isNaN(a[i]),
                    c + " iteration " + iteration + " element " + i + ": OpenVINO did not reproduce native's NaN "
                            + "at a beta=" + c.beta + " position, was " + a[i] + " (native=" + e[i] + ")");
        }
    }

    /**
     * K=1 removes summation-order freedom: these epilogues have an exact bit oracle, the framework
     * GEMM kernel ({@code usualGemm}: {@code alpha * (+0 + x*y) + beta * z}, each rounded). A host
     * BLAS is not that kernel: OpenBLAS accumulates into {@code beta * z}, so a -0 product over
     * {@code beta = -1} publishes -0 where the definition publishes +0. BLAS therefore stays off
     * for the exact comparison (the oracle and the DSP warmup alike) and is held to ADR-0141's
     * CONTRACT bound against the definition instead.
     */
    @ParameterizedTest(name = "rounded epilogue {0}")
    @EnumSource(value = DataType.class, names = {"FLOAT", "HALF", "BFLOAT16"})
    void roundedEpilogueDoesNotContractAcrossItsStore(DataType dtype) {
        String backendName = Nd4j.getBackend().getClass().getName().toLowerCase();
        assumeTrue(backendName.contains("cpu") || backendName.contains("native"),
                "the OpenVINO lane runs on the CPU/native backend");
        boolean blasEnabled = Nd4j.getEnvironment().isEnableBlas();
        try {
            roundedEpilogueAgainstFrameworkKernel(dtype);
        } finally {
            Nd4j.getEnvironment().setEnableBlas(blasEnabled);
        }
    }

    private void roundedEpilogueAgainstFrameworkKernel(DataType dtype) {
        float step = dtype == DataType.HALF ? 0x1p-10f
                : dtype == DataType.BFLOAT16 ? 0x1p-7f : 0x1p-23f;
        float alpha = 1.0f + step;
        float cancellationX = dtype == DataType.FLOAT ? 1.0f - step : 1.0f + step;
        float cancellationBias = dtype == DataType.FLOAT ? -1.0f : -(1.0f + 2.0f * step);
        // A real f32 FMA has a different answer. Do not accept a cancellation
        // test whose inputs accidentally fail to distinguish the two contracts.
        if (dtype == DataType.FLOAT) {
            assertTrue(Math.fma(cancellationX, alpha, cancellationBias) != 0.0f,
                    "the FMA control must differ from separately rounded MUL then ADD");
        }
        float[] samples = {cancellationX, -0.0f, 0.0f, Float.MIN_NORMAL, Float.MIN_VALUE,
                -Float.MIN_VALUE, Float.POSITIVE_INFINITY, Float.NEGATIVE_INFINITY, Float.NaN, Float.MAX_VALUE};
        float[] offsets = {cancellationBias, -0.0f, -0.0f, 0.0f, 0.0f, 0.0f,
                Float.NEGATIVE_INFINITY, Float.POSITIVE_INFINITY, 1.0f, -Float.MAX_VALUE};
        float[] xValues = new float[33];
        float[] biasValues = new float[33];
        for (int i = 0; i < xValues.length; i++) {
            xValues[i] = samples[i % samples.length];
            biasValues[i] = offsets[i % offsets.length];
        }
        Map<String, INDArray> inputs = new LinkedHashMap<>();
        inputs.put("x", Nd4j.createFromArray(xValues).reshape(33, 1).castTo(dtype));
        inputs.put("y", Nd4j.ones(dtype, 1, 1));
        inputs.put("bias", Nd4j.createFromArray(biasValues).reshape(33, 1).castTo(dtype));
        for (double beta : new double[]{0.0, 0.5, -1.0, Double.MAX_VALUE, -Double.MAX_VALUE}) {
            InferenceSession.setDynamicShapePlanEnabled(false);
            Nd4j.getEnvironment().setEnableBlas(true);
            INDArray hostBlas;
            try (SameDiff reference = roundedEpilogueGraph(dtype, alpha, beta)) {
                hostBlas = reference.output(inputs, "out").get("out").dup();
            }
            Nd4j.getEnvironment().setEnableBlas(false);
            INDArray expected;
            try (SameDiff reference = roundedEpilogueGraph(dtype, alpha, beta)) {
                expected = reference.output(inputs, "out").get("out").dup();
            }
            MatmulContractionBound.assertWithin(dtype + " beta=" + beta + " host BLAS", expected, hostBlas,
                    MatmulContractionBound.bound(inputs.get("x"), inputs.get("y"), false, false, false, alpha,
                            MatmulContractionBound.unitRoundoff(dtype), inputs.get("bias")));
            if (Float.isFinite((float) beta)) {
                assertEquals(0, Float.floatToRawIntBits(expected.getFloat(0)),
                        dtype + ": the native product must round before cancellation");
                if (dtype == DataType.FLOAT) {
                    assertEquals(1, Float.floatToRawIntBits(expected.getFloat(4)),
                            "the native oracle must preserve gradual underflow");
                }
            } else {
                for (int i = 0; i < expected.length(); i++) {
                    assertTrue(Float.isNaN(expected.getFloat(i)), "beta must overflow in AccT before multiplying zero");
                }
            }
            InferenceSession.setDynamicShapePlanEnabled(true);
            try (SameDiff sd = roundedEpilogueGraph(dtype, alpha, beta)) {
                sd.setDspAutoCompileEnabled(true);
                sd.setDspNativeAutoCompileEnabled(true);
                for (int replay = 0; replay < 3; replay++) {
                    INDArray actual = sd.output(inputs, "out").get("out");
                    assertEquals(dtype, actual.dataType());
                    assertArrayEquals(expected.shape(), actual.shape());
                    for (int i = 0; i < expected.length(); i++) {
                        // Canonicalize NaN payload only; all finite, Inf, zero
                        // sign and subnormal bits remain exact, with no epsilon.
                        assertEquals(Float.floatToIntBits(expected.getFloat(i)),
                                Float.floatToIntBits(actual.getFloat(i)),
                                dtype + " beta=" + beta + " replay=" + replay + " element=" + i);
                    }
                }
                DspHandle handle = sd.dsp();
                assertTrue(handle.isCompiled());
                int compiledMatmuls = 0;
                int compiledSlots = 0;
                for (int s = 0; s < handle.numSegments(); s++) {
                    JsonObject audit = new JsonParser().parse(handle.segmentCompilationAudit(s)).getAsJsonObject();
                    assertTrue(audit.has("operations"), audit.toString());
                    for (JsonElement entry : audit.getAsJsonArray("operations")) {
                        JsonObject op = entry.getAsJsonObject();
                        boolean matmul = "matmul".equals(op.get("opName").getAsString());
                        if (!matmul && dtype != DataType.FLOAT) continue;
                        assertTrue(audit.get("compiledByBackend").getAsString().contains("OpenVINO"), audit.toString());
                        assertTrue(op.get("wasCompiled").getAsBoolean(), op.toString());
                        assertTrue(!op.get("isNativeHandled").getAsBoolean(), op.toString());
                        compiledSlots++;
                        if (matmul) compiledMatmuls++;
                    }
                }
                assertEquals(1, compiledMatmuls, "the annotated epilogue must not be declined to native execution");
                if (dtype == DataType.FLOAT) {
                    assertEquals(2, compiledSlots, "both matmul and add must be compiled, not declined");
                    assertEquals(1, handle.numSegments(), "no artificial contraction partition");
                }
            }
        }
    }

    private static SameDiff roundedEpilogueGraph(DataType dtype, double alpha, double beta) {
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", dtype, 33, 1);
        SDVariable y = sd.placeHolder("y", dtype, 1, 1);
        SDVariable bias = sd.placeHolder("bias", dtype, 33, 1);
        new Mmul(sd, x, y, alpha, beta, false, false).outputVariable().add(bias).rename("out");
        sd.setOutputs("out");
        return sd;
    }

    private static int[] bits(INDArray array) {
        float[] values = array.dup().data().asFloat();
        int[] bits = new int[values.length];
        for (int i = 0; i < values.length; i++) {
            bits[i] = Float.floatToRawIntBits(values[i]);
        }
        return bits;
    }

    private static SameDiff graphFor(Case c) {
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.FLOAT, c.xShape());
        SDVariable y = sd.placeHolder("y", DataType.FLOAT, c.yShape());
        SDVariable product;
        if (c.serialFma) {
            product = new Mmul(sd, x, y, MMulTranspose.allFalse(), Mmul.Arithmetic.SERIAL_FMA).outputVariable();
        } else if (c.transposeResult) {
            assertEquals(1.0, c.alpha, c + ": Mmul takes transZ only at the default alpha");
            product = new Mmul(sd, x, y, c.transposeX, c.transposeY, true).outputVariable();
        } else {
            product = new Mmul(sd, x, y, c.alpha, c.beta, c.transposeX, c.transposeY).outputVariable();
        }
        if (c.fused) {
            SDVariable bias = sd.placeHolder("bias", DataType.FLOAT, c.outputShape());
            sd.nn().relu(product.add(bias), 0.0).rename("out");
        } else {
            product.rename("out");
        }
        sd.setOutputs("out");
        return sd;
    }
}
