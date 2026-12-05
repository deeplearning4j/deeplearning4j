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
package org.eclipse.deeplearning4j.nd4j.autodiff.samediff;

import com.google.gson.JsonElement;
import com.google.gson.JsonObject;
import com.google.gson.JsonParser;
import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.EnumSource;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.execution.DspHandle;
import org.nd4j.autodiff.samediff.execution.GraphExecutionMode;
import org.nd4j.autodiff.samediff.internal.InferenceSession;
import org.nd4j.common.tests.tags.TagNames;
import org.nd4j.linalg.api.blas.params.MMulTranspose;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.impl.reduce.Mmul;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.ops.transforms.Transforms;

import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * The oneDNN Graph backend lowers a GEMM from the shared MatmulContract
 * ({@code kernelspec::describeMatmulContract}, {@code libnd4j/include/graph/kernelspec/MatmulContract.h}),
 * the same contract {@link org.nd4j.autodiff.samediff.dsp.DspOpenVinoMatmulArgumentsTest} exercises for
 * OpenVINO -- this class is modeled directly on it. transZ contracts input 1 against input 0 with each
 * transpose negated, and alpha scales the accumulator in the epilogue (walked generically from
 * {@code contract.program.epilogue}, {@code OneDnnGraphKernelExprLane.cpp}'s
 * {@code emitOneDnnKernelExprMatmulSlot} -- the sole oneDNN Graph matmul supplier, ADR-0141 M4) before
 * the one store, as MmulHelper does; those GEMMs are lowered into a oneDNN Graph {@code MatMul} op (plus
 * a composed {@code Multiply} epilogue when alpha != 1), alone or fused with their neighbours, and match
 * helpers-off eager native within the dot-product error bound of two summation orders.
 *
 * <p>SERIAL_FMA's serial K order is outside every vendor contraction
 * ({@code kernelspec::matmulArgumentsReason}, consulted with this lane's declared
 * {@code MatmulLaneCapabilities} -- {@code EVALUATES_EPILOGUE} only, never {@code SERIAL_K}), so that
 * GEMM is not on the oneDNN Graph lane's vendor op list (ADR-0184): the lane supplies no native region and
 * runs no op natively, so the central dispatcher runs a SERIAL_FMA matmul as the native op (or on another
 * lane that states its association), in a segment of its own. Under the strict {@code
 * GraphExecutionMode.ONEDNN} (unsupported ranges fail closed rather than switching backends) a plan holding
 * one fails with a lowering error; under AUTO its result is native's own, bit for bit, and no oneDNN-owned
 * segment compiles the matmul. This contract verdict ({@code oneDnnMatmulLowers}) is the ONLY admission gate
 * for a SERIAL_FMA row: there is no second, independently-maintained arithmetic-order check.
 * {@link Case#SERIAL_FMA_ALONE} and {@link Case#SERIAL_FMA_ADD_RELU} (iArgs[3] = {@code
 * Mmul.Arithmetic.SERIAL_FMA.argument} = 1) pin exactly that: {@link #gemmArgumentsLowerFromTheSharedContract}
 * routes them to {@link #assertSerialFmaIsDeclined}.
 *
 * <p>{@link #legacyFourIArgMatmulIsAdmittedExactlyLikeThreeIArgForm} covers a specific regression class:
 * a legacy 4-iArg encoding (transposeA, transposeB, transZ, arithmetic=LEGACY) is schema-identical to the
 * 3-iArg form and must be admitted and lowered exactly the same way, not declined outright by a blanket
 * {@code numIArgs > 3} bound check. {@code oneDnnMatmulLowers}/{@code describeMatmulContract} (ADR-0141
 * M4) read only the specific iArgs they need and impose no independent arg-count bound of their own, so
 * this case pins behavioural equivalence between the two encodings against that sole supplier. CPU/native
 * backend only.
 *
 * <p>EVALUATES_EPILOGUE beta-zero case: {@link Case#BETA}, {@link Case#ALPHA_BETA},
 * {@link Case#BETA_TRANSPOSE_RESULT} and the {@code BETA_*} matrix cases exercise beta != 0, which
 * {@code matmulArgumentsReason} admits as {@code EVALUATES_EPILOGUE}: the compiled oneDNN segment composes
 * {@code MatMul -> Multiply(alpha) -> Add(_, betaConst) -> z}, where {@code betaConst} is the single
 * constant {@code gemmBetaEpilogueConstant} computes once ({@code beta*0.0} in double: +0 for finite
 * beta>0, -0 elided for finite beta<0, NaN for beta that is NaN or +-inf) and folds into
 * {@code contract.scalars} -- never a read of the output buffer's own pre-existing contents
 * ({@code OneDnnGraphKernelExprLane.cpp}'s {@code emitOneDnnKernelExprMatmulSlot} epilogue emission,
 * walked generically via {@code admitContract}/{@code emitContract}). This is exact, not merely
 * composed under a measured bound, because per ADR-0131 ("Framework-allocated op outputs are dense"),
 * eager SameDiff execution always hands a CUSTOM_OP a freshly allocated, zeroed output buffer on every
 * single call -- so native helpers-off eager execution of this op computes {@code alpha*(x.y) + beta*0}
 * every time, never {@code beta*(the previous call's output)} -- and DSP reproduces that same zeroing
 * guarantee for any matmul slot whose beta != 0 ({@code NativeSlot::needsZeroedOutput()}, fed by the
 * per-slot {@code matmulReadsOutputBuffer} resolution in
 * {@code NativePlanCompiler.cpp}/{@code NativeDynamicShapePlan.cpp}), which is exactly why beta's
 * contribution can be the single precomputed constant above rather than a value read back from the
 * buffer on every replay. {@link #assertBetaFeedbackAcrossReplay} asserts the finite-beta case holds for
 * real across {@link #ITERATIONS} replays, against a zero-zPrior reference recomputed fresh every
 * iteration -- not a reference allowed to drift by threading DSP's own previous output forward, which
 * would encode an accumulate-across-replay bug as the expectation instead of catching it -- and also
 * covers beta that is NaN or +-infinity, where {@code gemmBetaEpilogueConstant}'s constant is itself NaN
 * and must propagate to every output element.
 * {@link #negativeZeroAccumulatorBecomesPositiveZeroUnderBetaEpilogue} exercises the one rule a purely
 * numeric bound cannot see: a finite positive beta's +0 constant is added, not elided, so it turns an
 * exactly -0 accumulator into +0, bit for bit like native.
 */
@Tag(TagNames.FULL_CI)
@DisplayName("oneDNN Graph matmul arguments migrate onto the shared MatmulContract")
class OneDnnGraphMatmulArgumentsTest {

    private static final int M = 8;
    private static final int K = 16;
    private static final int N = 6;
    private static final int ITERATIONS = 3;

    enum Case {
        SERIAL_FMA_ADD_RELU(true, true, 1.0, 0.0, false, false, false),
        SERIAL_FMA_ALONE(false, true, 1.0, 0.0, false, false, false),
        PLAIN_ALONE(false, false, 1.0, 0.0, false, false, false),
        ALPHA_ADD_RELU(true, false, 2.0, 0.0, false, false, false),
        // (1+2^-23)^2 rounds before adding -(1+2^-22); FMA would leave +2^-46.
        ALPHA_CANCELLATION_ADD_RELU(true, false, 0x1.000002p0, 0.0, false, false, false),
        ALPHA_ALONE(false, false, 2.0, 0.0, false, false, false),
        ALPHA_TRANSPOSED_OPERANDS(false, false, -0.5, 0.0, true, true, false),
        TRANSPOSE_RESULT_ADD_RELU(true, false, 1.0, 0.0, false, false, true),
        TRANSPOSE_RESULT_ALONE(false, false, 1.0, 0.0, false, false, true),
        TRANSPOSE_RESULT_TRANSPOSED_LEFT(false, false, 1.0, 0.0, true, false, true),
        /** Beta multiplies a freshly zeroed framework output on every execution. */
        BETA(false, false, 1.0, 0.5, false, false, false),
        ALPHA_BETA(false, false, -0.5, -1.0, false, false, false),
        BETA_TRANSPOSE_RESULT(false, false, 1.0, 2.0, false, false, true),

        // EVALUATES_EPILOGUE beta matrix (class Javadoc): beta in
        // {0.5,-1,2,-0.0,NaN,+inf} x alpha in {1,-0.5} x fused in
        // {false,true}, mirroring DspOpenVinoMatmulArgumentsTest's beta
        // matrix for the OpenVINO lane. -0.0 takes the SAME dispatch path
        // as beta==0 (Java's -0.0 != 0.0 is false, like C++'s), so it
        // exercises the "beta==0.0 exactly skips the epilogue, no matter
        // the sign" branch of gemmBetaEpilogueConstant with no extra test
        // code below. NaN and +inf both make gemmBetaEpilogueConstant's
        // constant itself NaN (0*NaN and 0*+-inf are both NaN under
        // IEEE-754), so every output element becomes NaN uniformly --
        // assertBetaFeedbackAcrossReplay's isFinite(c.beta) branch asserts
        // that explicitly instead of a numeric contraction bound.
        BETA_HALF_ALPHA_ONE(false, false, 1.0, 0.5, false, false, false),
        BETA_HALF_ALPHA_ONE_FUSED(true, false, 1.0, 0.5, false, false, false),
        BETA_HALF_ALPHA_NEGHALF(false, false, -0.5, 0.5, false, false, false),
        BETA_HALF_ALPHA_NEGHALF_FUSED(true, false, -0.5, 0.5, false, false, false),
        BETA_NEG1_ALPHA_ONE(false, false, 1.0, -1.0, false, false, false),
        BETA_NEG1_ALPHA_ONE_FUSED(true, false, 1.0, -1.0, false, false, false),
        BETA_NEG1_ALPHA_NEGHALF(false, false, -0.5, -1.0, false, false, false),
        BETA_NEG1_ALPHA_NEGHALF_FUSED(true, false, -0.5, -1.0, false, false, false),
        BETA_TWO_ALPHA_ONE(false, false, 1.0, 2.0, false, false, false),
        BETA_TWO_ALPHA_ONE_FUSED(true, false, 1.0, 2.0, false, false, false),
        BETA_TWO_ALPHA_NEGHALF(false, false, -0.5, 2.0, false, false, false),
        BETA_TWO_ALPHA_NEGHALF_FUSED(true, false, -0.5, 2.0, false, false, false),
        BETA_NEGZERO_ALPHA_ONE(false, false, 1.0, -0.0, false, false, false),
        BETA_NEGZERO_ALPHA_ONE_FUSED(true, false, 1.0, -0.0, false, false, false),
        BETA_NEGZERO_ALPHA_NEGHALF(false, false, -0.5, -0.0, false, false, false),
        BETA_NEGZERO_ALPHA_NEGHALF_FUSED(true, false, -0.5, -0.0, false, false, false),
        BETA_NAN_ALPHA_ONE(false, false, 1.0, Double.NaN, false, false, false),
        BETA_NAN_ALPHA_ONE_FUSED(true, false, 1.0, Double.NaN, false, false, false),
        BETA_NAN_ALPHA_NEGHALF(false, false, -0.5, Double.NaN, false, false, false),
        BETA_NAN_ALPHA_NEGHALF_FUSED(true, false, -0.5, Double.NaN, false, false, false),
        BETA_POSINF_ALPHA_ONE(false, false, 1.0, Double.POSITIVE_INFINITY, false, false, false),
        BETA_POSINF_ALPHA_ONE_FUSED(true, false, 1.0, Double.POSITIVE_INFINITY, false, false, false),
        BETA_POSINF_ALPHA_NEGHALF(false, false, -0.5, Double.POSITIVE_INFINITY, false, false, false),
        BETA_POSINF_ALPHA_NEGHALF_FUSED(true, false, -0.5, Double.POSITIVE_INFINITY, false, false, false),
        BETA_NEGINF_ALPHA_ONE(false, false, 1.0, Double.NEGATIVE_INFINITY, false, false, false),
        BETA_NEGINF_ALPHA_ONE_FUSED(true, false, 1.0, Double.NEGATIVE_INFINITY, false, false, false),
        // A finite DOUBLE beta overflows when native casts it to the FLOAT32 accumulator type.
        // Precomputing beta*0 in DOUBLE would incorrectly yield zero instead of NaN.
        BETA_OVERFLOW_ALPHA_NEGHALF(false, false, -0.5, Double.MAX_VALUE, false, false, false),
        BETA_OVERFLOW_ALPHA_NEGHALF_FUSED(true, false, -0.5, Double.MAX_VALUE, false, false, false),
        BETA_NEGOVERFLOW_ALPHA_ONE(false, false, 1.0, -Double.MAX_VALUE, false, false, false),
        BETA_NEGOVERFLOW_ALPHA_ONE_FUSED(true, false, 1.0, -Double.MAX_VALUE, false, false, false);

        final boolean fused;
        final boolean serialFma;
        final double alpha;
        final double beta;
        final boolean transposeX;
        final boolean transposeY;
        final boolean transposeResult;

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

        /** oneDNN Graph composes the GEMM from the shared contract; otherwise the lane does not list it. */
        boolean composed() {
            return !serialFma;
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
        String backendName = Nd4j.getBackend().getClass().getName().toLowerCase();
        assumeTrue(backendName.contains("cpu") || backendName.contains("native"),
                "the oneDNN Graph backend runs on the CPU/native backend");
        assumeTrue(Nd4j.getBackend().buildInfo().contains("HAVE_ONEDNN"),
                "this test requires a build with the oneDNN Graph API");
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
        Nd4j.getRandom().setSeed(4303);
        Map<String, INDArray> inputs = new LinkedHashMap<>();
        inputs.put("x", Nd4j.rand(DataType.FLOAT, c.xShape()).subi(0.5));
        inputs.put("y", Nd4j.rand(DataType.FLOAT, c.yShape()).subi(0.5));
        if (c.fused) {
            inputs.put("bias", Nd4j.rand(DataType.FLOAT, c.outputShape()).subi(0.5));
        }

        if (c == Case.ALPHA_CANCELLATION_ADD_RELU) {
            inputs.get("x").assign(0.0);
            inputs.get("y").assign(0.0);
            for (int row = 0; row < M; row++) inputs.get("x").putScalar(row, 0, 0x1.000002p0f);
            for (int col = 0; col < N; col++) inputs.get("y").putScalar(0, col, 1.0f);
            inputs.get("bias").assign(-0x1.000004p0f);
            assertTrue(Math.fma(0x1.000002p0f, (float) c.alpha, -0x1.000004p0f) > 0.0f,
                    "the cancellation control must expose an actual FMA after relu");
        }
        if (c.beta != 0.0) {
            // Compare every replay with the same zero-prior native oracle; a previous DSP result
            // must never become the next execution's beta operand.
            assertBetaFeedbackAcrossReplay(c, inputs);
            return;
        }

        INDArray expected;
        InferenceSession.setDynamicShapePlanEnabled(false);
        try (SameDiff reference = graphFor(c)) {
            expected = reference.output(inputs, "out").get("out").dup();
        }
        assertArrayEquals(c.outputShape(), expected.shape(), c + ": native output shape");
        if (!c.composed()) {
            assertSerialFmaIsDeclined(c, inputs, expected);
            return;
        }
        INDArray bound = contractionBound(c, inputs, null);

        InferenceSession.setDynamicShapePlanEnabled(true);
        try (SameDiff sd = graphFor(c)) {
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);
            sd.setGraphExecutionMode(GraphExecutionMode.ONEDNN);
            for (int iteration = 0; iteration < ITERATIONS; iteration++) {
                INDArray actual = sd.output(inputs, "out").get("out");
                assertEquals(expected.dataType(), actual.dataType(), c + ": output dtype");
                assertArrayEquals(expected.shape(), actual.shape(), c + ": output shape");
                if (c == Case.ALPHA_CANCELLATION_ADD_RELU) {
                    assertArrayEquals(new int[M * N], bits(expected), "native must round the product first");
                    assertArrayEquals(bits(expected), bits(actual), "the compiled binary post-ops must not contract");
                } else {
                    assertWithinBound(c, iteration, expected, actual, bound);
                }
            }
            assertOneDnnOwnership(c, sd.dsp());
        }
    }

    /**
     * A SERIAL_FMA matmul is not on the oneDNN Graph lane's vendor op list (see the class Javadoc). Strict
     * {@code ONEDNN} fails closed -- the lane supplies no native region and runs no op natively -- and under AUTO
     * the plan runs the matmul as the native op: bit-exact with the helpers-off reference, never compiled into a
     * oneDNN-owned segment, and never reported as a native region the oneDNN lane supplied.
     */
    private static void assertSerialFmaIsDeclined(Case c, Map<String, INDArray> inputs, INDArray expected) {
        InferenceSession.setDynamicShapePlanEnabled(true);
        try (SameDiff strict = graphFor(c)) {
            strict.setDspAutoCompileEnabled(true);
            strict.setDspNativeAutoCompileEnabled(true);
            strict.setGraphExecutionMode(GraphExecutionMode.ONEDNN);
            RuntimeException failure = assertThrows(RuntimeException.class, () -> {
                for (int iteration = 0; iteration < ITERATIONS; iteration++) strict.output(inputs, "out");
            }, c + ": strict ONEDNN must fail closed for a SERIAL_FMA matmul, never run it natively");
            StringBuilder message = new StringBuilder();
            for (Throwable t = failure; t != null; t = t.getCause()) {
                if (t.getMessage() != null) message.append(t.getMessage()).append(' ');
            }
            String lowered = message.toString().toLowerCase();
            assertTrue(lowered.contains("lower") || lowered.contains("compile") || lowered.contains("admit"),
                    c + ": the failure must identify the missing lowering, not an unrelated error: " + lowered);
        }
        try (SameDiff sd = graphFor(c)) {
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);
            sd.setGraphExecutionMode(GraphExecutionMode.AUTO);
            for (int iteration = 0; iteration < ITERATIONS; iteration++) {
                INDArray actual = sd.output(inputs, "out").get("out");
                assertEquals(expected.dataType(), actual.dataType(), c + ": output dtype");
                assertArrayEquals(expected.shape(), actual.shape(), c + ": output shape");
                assertArrayEquals(bits(expected), bits(actual),
                        c + " iteration " + iteration + ": not bit-exact with native. expected=" + expected
                                + " actual=" + actual);
            }
            DspHandle handle = sd.dsp();
            for (int s = 0; s < handle.numSegments(); s++) {
                String backend = handle.segmentCompiledBackend(s);
                String audit = handle.segmentCompilationAudit(s);
                if (backend == null || !backend.contains("OneDNN") || audit == null) continue;
                assertFalse(audit.contains("\"opName\":\"matmul\""),
                        c + ": a oneDNN-owned segment lists the SERIAL_FMA matmul the lane does not carry: "
                                + audit);
                assertFalse(audit.contains("\"isNativeHandled\":true") || audit.contains("NativeSlotRegion"),
                        c + ": a delegation lane supplies no native region (segment " + s + "): " + audit);
            }
        }
    }

    /**
     * The lane evaluates the shared epilogue with {@code EVALUATES_EPILOGUE}. Beta is cast to
     * the accumulator type before multiplication by the freshly zeroed framework output; no
     * previous-output binding, scratch copy or lane-specific alpha/beta expression is involved.
     *
     * <p>Per ADR-0131 ("Framework-allocated op outputs are dense"), eager SameDiff execution
     * always hands a CUSTOM_OP a freshly allocated, zeroed output buffer -- on every single call,
     * not only the first. So native helpers-off eager execution of this op computes
     * {@code alpha*(x.y) + beta*0} every single time: zPrior is the zero buffer on every call,
     * never the previous call's actual output. A DSP slot whose beta makes it read its own output
     * must reproduce that exact zeroing before every single replay instead of accumulating
     * against a stale or garbage buffer across warmup/freeze/replay
     * ({@code NativeSlot::needsZeroedOutput()}, fed by the per-slot
     * {@code matmulReadsOutputBuffer} resolution in
     * {@code NativePlanCompiler.cpp}/{@code NativeDynamicShapePlan.cpp}).
     *
     * <p>This asserts that invariant for real: the SAME zero-zPrior native reference (computed
     * once via {@link #nativeBetaReference}, since the inputs never change across iterations
     * here) must match DSP's actual output on every single iteration. An earlier revision of this
     * test fed DSP's own previous actual output forward as the next iteration's "expected"
     * zPrior, which encoded the accumulate-across-replay bug as the expectation instead of
     * catching it -- a correct plan and a buggy one are both internally self-consistent under
     * that comparison; only comparing against the true (zero-zPrior) native semantics catches the
     * divergence.
     */
    private static void assertBetaFeedbackAcrossReplay(Case c, Map<String, INDArray> inputs) {
        INDArray zero = Nd4j.zeros(DataType.FLOAT, c.outputShape());
        INDArray expected = nativeBetaReference(c, inputs, zero);

        if (!Float.isFinite((float) c.beta)) {
            // Beta is NaN or becomes infinite when cast to FLOAT32; beta*zero is NaN.
            // This must be evaluated in the shared accumulator type, not pre-folded in DOUBLE.
            // Under IEEE-754 (0*NaN and 0*+-inf are both NaN), that NaN
            // poisons every output element uniformly through the epilogue's
            // Add, so this asserts isNaN-position agreement rather than a
            // numeric contraction bound, which cannot bound a non-finite
            // expected value.
            assertEveryElementIsNaN(expected, c + ": native helpers-off reference (beta=" + c.beta + ")");

            InferenceSession.setDynamicShapePlanEnabled(true);
            try (SameDiff sd = graphFor(c)) {
                sd.setDspAutoCompileEnabled(true);
                sd.setDspNativeAutoCompileEnabled(true);
                sd.setGraphExecutionMode(GraphExecutionMode.ONEDNN);
                for (int iteration = 0; iteration < ITERATIONS; iteration++) {
                    INDArray actual = sd.output(inputs, "out").get("out");
                    assertEquals(expected.dataType(), actual.dataType(), c + ": output dtype");
                    assertArrayEquals(expected.shape(), actual.shape(), c + ": output shape");
                    assertEveryElementIsNaN(actual, c + " iteration " + iteration + ": oneDNN output");
                }
                assertOneDnnOwnership(c, sd.dsp());
            }
            return;
        }

        double expectedSum = expected.sumNumber().doubleValue();
        assertTrue(Double.isFinite(expectedSum),
                c + ": native helpers-off reference (zero zPrior) is non-finite: " + expected);
        assertTrue(expectedSum != 0.0,
                c + ": native helpers-off reference (zero zPrior) is all-zero, this case would not exercise "
                        + "a real matmul");
        INDArray bound = contractionBound(c, inputs, zero);

        InferenceSession.setDynamicShapePlanEnabled(true);
        try (SameDiff sd = graphFor(c)) {
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);
            sd.setGraphExecutionMode(GraphExecutionMode.ONEDNN);

            for (int iteration = 0; iteration < ITERATIONS; iteration++) {
                INDArray actual = sd.output(inputs, "out").get("out");
                assertEquals(expected.dataType(), actual.dataType(), c + ": output dtype");
                assertArrayEquals(expected.shape(), actual.shape(), c + ": output shape");
                assertWithinBound(c, iteration, expected, actual, bound);
            }
            assertOneDnnOwnership(c, sd.dsp());
        }
    }

    /** Every element of {@code array} must be NaN (beta is NaN or +-infinity; see the class Javadoc). */
    private static void assertEveryElementIsNaN(INDArray array, String context) {
        float[] values = array.dup().data().asFloat();
        for (int i = 0; i < values.length; i++) {
            assertTrue(Float.isNaN(values[i]), context + " element " + i + " is not NaN: " + values[i]);
        }
    }

    /**
     * The "helpers-off eager native" ground truth for one beta iteration,
     * {@code alpha*(x.y) + beta*zPrior}, computed via the INDArray-based {@link Mmul} overload
     * that takes an explicit output array -- the same in-place accumulate contract BLAS beta
     * uses (e.g. {@code BaseLevel2#gemv}) -- rather than the SDVariable/graph overloads, none of
     * which expose a pre-existing output operand. Helpers stay disallowed from {@link #setUp()}
     * for the whole test method, so this runs the same native path a composed-but-disabled
     * oneDNN segment would fall back to.
     */
    private static INDArray nativeBetaReference(Case c, Map<String, INDArray> inputs, INDArray zPrior) {
        INDArray z = zPrior.dup();
        MMulTranspose mt = MMulTranspose.builder()
                .transposeA(c.transposeX)
                .transposeB(c.transposeY)
                .transposeResult(c.transposeResult)
                .build();
        Mmul op = new Mmul(inputs.get("x"), inputs.get("y"), z, c.alpha, c.beta, mt);
        INDArray product = Nd4j.exec(op)[0].dup();
        if (!c.fused) return product;
        // graphFor's fused tail, relu(product + bias, 0.0), through the same native ops.
        return Transforms.relu(product.add(inputs.get("bias")), false);
    }

    /**
     * EVALUATES_EPILOGUE: the one rule a purely numeric contraction bound cannot exercise, because it
     * only bounds magnitude, never a zero value's sign. {@code gemmBetaEpilogueConstant} elides the
     * epilogue's Add only when its own constant is exactly -0 (finite negative beta); for a finite
     * <b>positive</b> beta the constant is exactly +0 and is NOT elided, because {@code x + +0.0} is not
     * the identity when {@code x} is exactly -0 ({@code -0.0 + +0.0 == +0.0 != -0.0}).
     *
     * <p>Zeroing x's first row makes that row's raw dot product exactly zero, but its SIGN is not
     * pinned down -- it is a sum of signed-zero products ({@code +0.0 * y[k][n]}), and whether that
     * collapses to +0.0 or -0.0 depends on y's signs and the accumulation order, which this test does
     * not control. The point is that it does not need to: a negative alpha scales either +0.0 to -0.0,
     * or -0.0 to +0.0 ({@code negative * +-0.0} flips the sign), and beta=0.5 (finite, positive) then
     * adds its own +0.0 constant, which forces the sum back to +0.0 in <b>both</b> cases ({@code x + +0.0
     * == +0.0} for any signed zero x). So the final result is +0.0 regardless of which sign the raw
     * accumulator happened to take -- matching native's identical {@code alpha*(x.y) + beta*0.0}
     * arithmetic over the same freshly zeroed ADR-0131 buffer -- and an implementation that incorrectly
     * elides the Add instead of performing it would leave the -0.0-alpha-scaled branch wrong (still -0.0
     * instead of +0.0), so the test still has bite. Asserted on raw bits, since
     * {@code assertEquals(0.0f, 0.0f)} does not distinguish +0 from -0.
     */
    @Test
    @DisplayName("a -0 accumulator plus beta's +0 epilogue constant becomes +0, matching native, never elided")
    void negativeZeroAccumulatorBecomesPositiveZeroUnderBetaEpilogue() {
        double alpha = -0.5;
        double beta = 0.5;
        INDArray x = Nd4j.zeros(DataType.FLOAT, M, K);
        INDArray y = Nd4j.ones(DataType.FLOAT, K, N);

        INDArray z = Nd4j.zeros(DataType.FLOAT, M, N);
        Mmul nativeOp = new Mmul(x, y, z, alpha, beta, MMulTranspose.allFalse());
        INDArray expected = Nd4j.exec(nativeOp)[0].dup();
        float expectedCorner = expected.getFloat(0, 0);
        assertEquals(0.0f, expectedCorner, "native row 0 col 0 is not exactly zero: " + expectedCorner);
        assertEquals(0, Float.floatToRawIntBits(expectedCorner),
                "native row 0 col 0 is -0, not +0 -- this case does not exercise the +0-add rule it targets: "
                        + "raw bits=" + Integer.toHexString(Float.floatToRawIntBits(expectedCorner)));

        InferenceSession.setDynamicShapePlanEnabled(true);
        Map<String, INDArray> inputs = new LinkedHashMap<>();
        inputs.put("x", x);
        inputs.put("y", y);
        try (SameDiff sd = SameDiff.create()) {
            SDVariable xVar = sd.placeHolder("x", DataType.FLOAT, M, K);
            SDVariable yVar = sd.placeHolder("y", DataType.FLOAT, K, N);
            new Mmul(sd, xVar, yVar, alpha, beta, false, false).outputVariable().rename("out");
            sd.setOutputs("out");
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);
            sd.setGraphExecutionMode(GraphExecutionMode.ONEDNN);
            for (int iteration = 0; iteration < ITERATIONS; iteration++) {
                INDArray actual = sd.output(inputs, "out").get("out");
                assertArrayEquals(bits(expected), bits(actual),
                        "oneDNN iteration " + iteration + ": beta epilogue must preserve native zero signs");
                float actualCorner = actual.getFloat(0, 0);
                assertEquals(0.0f, actualCorner,
                        "oneDNN iteration " + iteration + " row 0 col 0 is not exactly zero: " + actualCorner);
                assertEquals(0, Float.floatToRawIntBits(actualCorner),
                        "oneDNN iteration " + iteration + " row 0 col 0 sign bit is negative (-0); the beta "
                                + "epilogue's +0 constant was elided instead of added: raw bits="
                                + Integer.toHexString(Float.floatToRawIntBits(actualCorner)));
            }
            assertOneDnnOwnership(Case.BETA_HALF_ALPHA_NEGHALF, sd.dsp());
        }
    }

    /**
     * A legacy 4-iArg matmul (transposeA, transposeB, transZ, arithmetic=LEGACY, i.e.
     * {@code Mmul.Arithmetic.LEGACY.argument == 0} explicitly present as iArgs[3]) is schema-identical
     * to the 3-iArg form and must be admitted and lowered exactly the same way -- not declined by a
     * blanket {@code numIArgs > 3} bound check, which would wrongly treat the explicit LEGACY tag as an
     * unsupported schema. {@code oneDnnMatmulLowers} and {@code describeMatmulContract}/{@code
     * matmulArgumentsReason} (ADR-0141 M4) are the sole admission and lowering path and impose no
     * arg-count bound of their own, so this case is a behavioural-equivalence pin against that sole
     * supplier. At the default alpha=1/beta=0 this composes a bare MatMul with no epilogue; the vendor
     * contraction still sums K in its own order, so it matches native within
     * {@link Case#PLAIN_ALONE}'s contraction bound, like every other composed GEMM.
     */
    @Test
    @DisplayName("a legacy 4-iArg matmul (explicit arithmetic=LEGACY) is admitted and lowered like the 3-iArg form")
    void legacyFourIArgMatmulIsAdmittedExactlyLikeThreeIArgForm() {
        Nd4j.getRandom().setSeed(4303);
        Map<String, INDArray> inputs = new LinkedHashMap<>();
        inputs.put("x", Nd4j.rand(DataType.FLOAT, M, K).subi(0.5));
        inputs.put("y", Nd4j.rand(DataType.FLOAT, K, N).subi(0.5));

        INDArray expected;
        InferenceSession.setDynamicShapePlanEnabled(false);
        try (SameDiff reference = legacyFourIArgGraph()) {
            expected = reference.output(inputs, "out").get("out").dup();
        }
        assertArrayEquals(new long[]{M, N}, expected.shape(), "native output shape");
        INDArray bound = contractionBound(Case.PLAIN_ALONE, inputs, null);

        InferenceSession.setDynamicShapePlanEnabled(true);
        try (SameDiff sd = legacyFourIArgGraph()) {
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);
            sd.setGraphExecutionMode(GraphExecutionMode.ONEDNN);
            for (int iteration = 0; iteration < ITERATIONS; iteration++) {
                INDArray actual = sd.output(inputs, "out").get("out");
                assertEquals(expected.dataType(), actual.dataType(), "legacy 4-iArg matmul: output dtype");
                assertArrayEquals(expected.shape(), actual.shape(), "legacy 4-iArg matmul: output shape");
                assertWithinBound(Case.PLAIN_ALONE, iteration, expected, actual, bound);
            }

            DspHandle handle = sd.dsp();
            assertTrue(handle.isCompiled(), "legacy 4-iArg matmul plan was not compiled");
            boolean matmulCompiledByOneDnn = false;
            StringBuilder audits = new StringBuilder();
            for (int s = 0; s < handle.numSegments(); s++) {
                String auditJson = handle.segmentCompilationAudit(s);
                if (auditJson == null || auditJson.isEmpty()) continue;
                audits.append(auditJson).append('\n');
                JsonObject audit = new JsonParser().parse(auditJson).getAsJsonObject();
                String backend = audit.has("compiledByBackend") ? audit.get("compiledByBackend").getAsString() : "";
                if (!backend.contains("OneDNN") || !audit.has("operations")) continue;
                for (JsonElement element : audit.getAsJsonArray("operations")) {
                    JsonObject op = element.getAsJsonObject();
                    if (!"matmul".equals(op.get("opName").getAsString())) continue;
                    boolean compiled = op.get("wasCompiled").getAsBoolean();
                    boolean nativeHandled = op.get("isNativeHandled").getAsBoolean();
                    assertTrue(compiled && !nativeHandled,
                            "oneDNN did not lower the legacy 4-iArg matmul the shared contract expresses: " + op);
                    matmulCompiledByOneDnn = true;
                }
            }
            assertTrue(matmulCompiledByOneDnn,
                    "no oneDNN segment compiled the legacy 4-iArg matmul. Audits:\n" + audits);
        }
    }

    private static SameDiff legacyFourIArgGraph() {
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.FLOAT, M, K);
        SDVariable y = sd.placeHolder("y", DataType.FLOAT, K, N);
        new Mmul(sd, x, y, MMulTranspose.allFalse(), Mmul.Arithmetic.LEGACY).outputVariable().rename("out");
        sd.setOutputs("out");
        return sd;
    }

    /**
     * {@link MatmulContractionBound} for this case. The bias add and, when {@code c.beta != 0},
     * the epilogue's {@code Multiply(zPrior, beta)} are separately rounded addends; gamma_K only
     * bounds the K-contraction reordering, which beta's single epilogue multiply-add does not
     * take part in. {@code zPrior} is ignored (may be {@code null}) whenever {@code c.beta == 0}.
     */
    private static INDArray contractionBound(Case c, Map<String, INDArray> inputs, INDArray zPrior) {
        List<INDArray> addends = new ArrayList<>();
        if (c.fused) addends.add(inputs.get("bias"));
        if (c.beta != 0.0) addends.add(zPrior.castTo(DataType.DOUBLE).muli(c.beta));
        return MatmulContractionBound.bound(inputs.get("x"), inputs.get("y"), c.transposeX, c.transposeY,
                c.transposeResult, c.alpha, MatmulContractionBound.FLOAT_UNIT_ROUNDOFF,
                addends.toArray(new INDArray[0]));
    }

    private static void assertWithinBound(Case c, int iteration, INDArray expected, INDArray actual,
                                          INDArray bound) {
        MatmulContractionBound.assertWithin(c + " iteration " + iteration + " (oneDNN)", expected, actual, bound);
    }

    /**
     * Every segment's audit (DspHandle#segmentCompilationAudit: compiledByBackend and
     * operations[{slotIndex, opName, wasCompiled, isNativeHandled, reason}]). A composed GEMM is
     * compiled by a oneDNN-owned segment, and no entry of that segment is native-handled: the lane is a
     * delegation lane (ADR-0184) that supplies no native region. A fused case compiles both of the
     * matmul's neighbours into the oneDNN-owned segment: the add, and the relu -- which oneDNN Graph would fuse
     * onto the add as a post-op where a NaN resolves to the threshold (its ReLU and Clamp ops also turn NaN and
     * -0 into +0), so the lane opens a new graph island at the relu and its Maximum compiles to a partition of
     * its own on native's own NaN/-0 rule.
     */
    private static void assertOneDnnOwnership(Case c, DspHandle handle) {
        assertTrue(handle.isCompiled(), c + ": the DSP plan was not compiled");
        StringBuilder audits = new StringBuilder();
        int oneDnnCompiledNeighbours = 0;
        boolean matmulCompiledByOneDnn = false;
        boolean reluCompiledByOneDnn = false;
        for (int s = 0; s < handle.numSegments(); s++) {
            String auditJson = handle.segmentCompilationAudit(s);
            if (auditJson == null || auditJson.isEmpty()) continue;
            audits.append(auditJson).append('\n');
            JsonObject audit = new JsonParser().parse(auditJson).getAsJsonObject();
            String backend = audit.has("compiledByBackend") ? audit.get("compiledByBackend").getAsString() : "";
            if (!backend.contains("OneDNN") || !audit.has("operations")) continue;
            for (JsonElement element : audit.getAsJsonArray("operations")) {
                JsonObject op = element.getAsJsonObject();
                boolean compiled = op.get("wasCompiled").getAsBoolean();
                boolean nativeHandled = op.get("isNativeHandled").getAsBoolean();
                assertTrue(compiled && !nativeHandled,
                        c + ": a oneDNN-owned segment must compile every slot into a vendor partition, with no "
                                + "native-handled entry: " + op);
                if ("matmul".equals(op.get("opName").getAsString())) {
                    matmulCompiledByOneDnn = true;
                } else {
                    oneDnnCompiledNeighbours++;
                    if ("relu".equals(op.get("opName").getAsString())) reluCompiledByOneDnn = true;
                }
            }
        }
        assertTrue(matmulCompiledByOneDnn, c + ": no oneDNN segment compiled the GEMM. Audits:\n" + audits);
        if (c.fused) {
            assertEquals(2, oneDnnCompiledNeighbours,
                    c + ": the add and the relu must both compile into the oneDNN segment. Audits:\n" + audits);
            assertTrue(reluCompiledByOneDnn,
                    c + ": relu must compile to a vendor partition of its own. Audits:\n" + audits);
        }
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
            Mmul mm = new Mmul(sd, x, y, c.transposeX, c.transposeY, true);
            // The transZ constructor only exposes its default alpha=1.0/beta=0.0 tArgs pair (no
            // overload combines transposeZ with a custom beta); rebuild them explicitly so
            // BETA_TRANSPOSE_RESULT's beta reaches the op -- describeMatmulContract (walked by
            // OneDnnGraphKernelExprLane.cpp's emitOneDnnKernelExprMatmulSlot, the sole oneDNN Graph
            // matmul supplier) reads tArgs[0]/tArgs[1] off the op itself, not off how the Java wrapper
            // was constructed. removeTArgument removes by value (List.remove
            // (Object), not by index), so this is deterministic regardless of c.alpha/c.beta.
            mm.removeTArgument(1.0);
            mm.removeTArgument(0.0);
            mm.addTArgument(c.alpha, c.beta);
            product = mm.outputVariable();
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
