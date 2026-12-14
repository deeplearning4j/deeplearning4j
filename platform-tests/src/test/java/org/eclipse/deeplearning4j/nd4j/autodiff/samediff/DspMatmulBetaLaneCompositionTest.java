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

import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.diagnostics.DspDiagnostics;
import org.nd4j.autodiff.samediff.execution.DspHandle;
import org.nd4j.autodiff.samediff.execution.GraphExecutionMode;
import org.nd4j.autodiff.samediff.internal.InferenceSession;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.impl.reduce.Mmul;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.nativeblas.NativeOpsHolder;

import java.util.LinkedHashMap;
import java.util.Map;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Matmul-family round: a matmul slot's beta term is admitted into the shared, backend-agnostic
 * {@code kernelspec::MatmulContract} ({@code matmulSlotProgram}/{@code describeMatmulContract})
 * from exactly two capabilities ({@code MatmulLaneCapabilities}): {@code BETA_READS_OUTPUT} (the
 * lane binds the slot's own output buffer as a real {@code zPrior} operand -- oneDNN only) or the
 * new {@code EVALUATES_EPILOGUE} (the lane walks the program's epilogue {@code ExprGraph} and
 * scalars generically via {@code admitContractProgram}/{@code emitContract}, rather than hardcoding
 * a fixed epilogue shape). Both are exact, never approximate: DSP clears
 * {@code OP_TRAIT_FULLY_WRITING} for any matmul slot whose beta != 0
 * ({@code dsp::matmulReadsOutputBuffer}, consulted by {@code NativePlanCompiler.cpp} and
 * {@code NativeDynamicShapePlan.cpp}), so that slot's output is freshly zeroed on every execute --
 * exactly matching eager, where a framework-allocated output is zeroed per ADR-0131. beta's
 * contribution is therefore always {@code beta * 0.0} computed in the output type: {@code +0} for a
 * finite positive beta, {@code -0} for a finite negative beta (elided: {@code x + -0 == x} is an
 * exact identity for every finite x, +-0 and NaN -- adding {@code +0} is NOT elided, since it is not
 * an identity when {@code x == -0}), and {@code NaN} for a beta that is NaN or +-infinite (IEEE-754
 * {@code 0 * +-inf == NaN}, poisoning every output element, not just the ones a real accumulation
 * would reach).
 *
 * <p>This class is the cross-lane admission/composition check: for every {@link LaneUnderTest}
 * lane that is an actual {@code kernelspec::MatmulContract} consumer (confirmed by a repo-wide
 * grep for {@code describeMatmulContract}/{@code matmulArgumentsReason} call sites, not assumed),
 * it forces that lane's own {@link LaneUnderTest#mode}, sweeps alpha, beta (including a non-finite
 * beta and signed-zero beta, never just a representative positive value), and an optional fused
 * relu(+bias) consumer, and asserts:
 * <ul>
 *   <li>the slot is EMITTED into the lane ({@link LaneUnderTest#assertEmittedInLane}) exactly when
 *       that lane's capability admits this beta, and otherwise SUPPLIED natively
 *       ({@link LaneUnderTest#assertSuppliedNative}) -- never silently compiled wrong;</li>
 *   <li>a non-finite beta poisons every output element with NaN on both sides, regardless of
 *       admission;</li>
 *   <li>a finite beta's result sits within the same two-summation-order dot-product contraction
 *       bound {@code DspOpenVinoMatmulArgumentsTest} already uses for pure alpha when the slot is
 *       composed into the lane (beta's own contribution does not widen that bound: it is exactly
 *       zero magnitude, never a rounding source), or is bit-for-bit identical to native eager when
 *       the slot declines and runs as a plain native region instead.</li>
 * </ul>
 *
 * <p><b>Lane roster and admission by lane:</b>
 * <ul>
 *   <li>{@link LaneUnderTest#ONEDNN_GRAPH} -- declares {@code EVALUATES_EPILOGUE}, never
 *       {@code BETA_READS_OUTPUT} (confirmed at every {@code describeMatmulContract}/
 *       {@code matmulArgumentsReason} call site: {@code OneDnnGraphKernelExprLane.cpp},
 *       {@code OneDnnGraphEmitterCatalog.cpp} -- oneDNN Graph does not bind the slot's own
 *       output buffer as a real operand; a repo-wide grep for
 *       {@code MatmulLaneCapabilities::BETA_READS_OUTPUT} has zero real callers, only the gate
 *       check itself in {@code MatmulContract.cpp}). Admits every beta tested here
 *       unconditionally (see {@code OneDnnGraphMatmulArgumentsTest}'s own
 *       dedicated beta cases). Covered here for cross-lane composition parity.</li>
 *   <li>{@link LaneUnderTest#TRITON} -- both matmul admission paths declare
 *       {@code EVALUATES_EPILOGUE}: {@code TiledGemmSlot}'s {@code describeMatmulContract} call in
 *       {@code TritonIRBuilder_module.cpp}'s {@code resolveTiledGemm} (TILED_DOT), and the
 *       per-element reference kernel's {@code describeMatmulContract} call in
 *       {@code TritonIRBuilder_sections.cpp}'s {@code emitPerElementMatmul}, which additionally
 *       declares {@code SERIAL_K} (SERIAL_FMA's strictly-ordered K accumulation, gated on
 *       {@code TritonTargetDispatch::supportsSerialKAccumulation()}, not a raw NVIDIA enum check).
 *       Both walk {@code contract.program.epilogue}'s {@code ExprGraph} generically through the
 *       Triton expr dispatch table ({@code TritonKernelExprLane::emitMatmulEpilogue} for the
 *       per-element path, the shared {@code emitKernelExprContract} for the tiled path)
 *       instead of reading alpha/beta from the slot's raw {@code tArgs} directly, and set
 *       {@code TritonExprLane::fuseMultiplyAdd = false} for that walk so the alpha multiply and
 *       beta add are two separately rounded steps -- matching matmul.h's own
 *       {@code fma(a, b, -0.0)}-then-add sequence bit-for-bit at the signed-zero-underflow case a
 *       single fused multiply-add would get wrong (see
 *       {@link #contractionBarrierUnderflowSignIsExact}). Admits every beta tested here, same
 *       bucket as {@code ONEDNN_GRAPH}/{@code VULKAN}/{@code TPU}.</li>
 *   <li>{@link LaneUnderTest#OPENVINO} -- both {@code describeMatmulContract} call sites in
 *       {@code OpenVinoGraphBackend.cpp} (admission and compile) declare {@code EVALUATES_EPILOGUE}
 *       and evaluate the {@code MatmulProgram}'s epilogue generically via the same
 *       {@code admitContractProgram}/{@code emitContract} mechanism ACL/NNAPI/MLX use. The alpha
 *       multiply and beta add stay separately rounded through the lane's no-contraction RT info,
 *       which the patched OpenVINO compiler ({@code libnd4j/cmake/patch_openvino.cmake}) preserves
 *       through {@code EliminateConvert}, {@code mul_add_to_fma} and {@code MatMulMultiplyFusion}.
 *       Admits every beta tested here.</li>
 *   <li>{@link LaneUnderTest#TPU} -- {@code StableHloGraphLowering.cpp}'s matmul
 *       recipe (both the {@code SERIAL_FMA} while-loop and the legacy {@code TILED_DOT} branch)
 *       calls {@code kernelspec::describeMatmulContract(..., MatmulLaneCapabilities::EVALUATES_EPILOGUE)}
 *       and decodes alpha/beta through the {@code kernelspec::matmulEpilogueScalarsOf} accessor,
 *       so it admits every beta tested here, same bucket as {@code ONEDNN_GRAPH}. beta's contribution
 *       is emitted as a compile-time {@code stablehlo.constant} (never a live boundary read of the
 *       slot's own output -- ADR-0131's always-pre-zeroed identity), and the alpha multiply is
 *       followed by an explicit {@code stablehlo.optimization_barrier} before the beta add, since
 *       plain StableHLO has no per-instruction no-contraction attribute and XLA's
 *       algebraic-simplifier/fusion passes can otherwise fold a multiply feeding an add into one
 *       fused step. <b>Not verified by execution</b> (synchk type-check only on the TPU
 *       {@code compile_commands.json} entry; no TPU build or {@code nd4j-tpu} run was performed) --
 *       see {@link LaneUnderTest}'s own TPU caveat, which still applies to {@code assertEmittedInLane}'s
 *       {@code FORCED_MODE_AUDIT} strategy for this lane.</li>
 *   <li>{@link LaneUnderTest#VULKAN} -- {@code VulkanExprLane}'s matmul epilogue walk declares
 *       {@code EVALUATES_EPILOGUE} ({@code VulkanMatmulContract} consults the shared
 *       {@code kernelspec::MatmulContract}), with the epilogue {@code MUL} carrying the SPIR-V
 *       {@code NoContraction} decoration (or {@code precise} for a GLSL emitter) via the lane's
 *       ordinary expression walk, and the {@code SERIAL_FMA} row declaring
 *       {@code SPV_KHR_float_controls DenormPreserve} for fp32/fp16 when the device reports the
 *       matching {@code shaderDenormPreserveFloat32}/{@code Float16} property (never silently
 *       rejecting or flushing a dtype lacking that property -- it must still {@code .supply()} to
 *       {@code NativeSlotRegion}). <b>Not verified by execution</b> from this Java-side wiring: no
 *       {@code nd4j-vulkan} build or run was performed here.</li>
 * </ul>
 *
 * <p>Not included: ACL/NNAPI/MLX (own {@code EVALUATES_EPILOGUE} already, but have no
 * {@link LaneUnderTest} constant -- no forceable {@link GraphExecutionMode} of their own to drive
 * this harness; their admission is exercised directly by their own backend tests). Hexagon (no
 * in-repo matmul emission code at all -- an external vendor-AOT artifact pipeline, nothing to force
 * or audit here). CPU-MLIR, NVRTC, PTX (confirmed absent from the {@code MatmulContract}-consumer
 * grep -- never consult {@code MatmulContract} for any op).
 */
@Tag("dsp")
class DspMatmulBetaLaneCompositionTest {

    private static final int M = 8;
    private static final int K = 16;
    private static final int N = 6;
    /** Warmup call that freezes shapes, the post-freeze call that compiles and commits its own
     *  warmup output, then the call that actually executes the lane's compiled artifact. */
    private static final int LANE_CALLS = 3;

    private static final LaneUnderTest[] LANES =
            {LaneUnderTest.TRITON, LaneUnderTest.ONEDNN_GRAPH, LaneUnderTest.OPENVINO,
                    LaneUnderTest.VULKAN, LaneUnderTest.TPU};
    private static final double[] ALPHAS = {1.0, -0.5};
    /** Includes signed zero (must be elided exactly like +0) and a non-finite beta (must poison
     *  with NaN, never be silently skipped), not just representative finite nonzero values. */
    private static final double[] BETAS = {0.5, -1.0, 2.0, -0.0, Double.NaN,
            Double.POSITIVE_INFINITY, Double.NEGATIVE_INFINITY, Double.MAX_VALUE, -Double.MAX_VALUE};
    private static final boolean[] FUSED = {false, true};

    private boolean previousHelpers;
    private boolean previousTritonCompileAll;
    private String previousTritonIncludeTypes;

    @BeforeEach
    void setUp() {
        previousHelpers = Nd4j.getEnvironment().helpersAllowed();
        // Keep the native-eager reference and DSP's own gap/native execution on the exact same
        // code path on every backend (see DspOpenVinoMatmulArgumentsTest, OneDnnGraphMatmulArgumentsTest):
        // a bit-exact decline-path comparison is only meaningful if both sides run identical code.
        Nd4j.getEnvironment().allowHelpers(false);
        // Plain GraphExecutionMode.TRITON keeps a legacy-arithmetic MATMUL section on cuBLAS by
        // policy (SectionTypeConfig MATMUL compiledByDefault=false, shouldStayNativeOrdered): an
        // explicit MATMUL include is still required to route it through
        // resolveTiledGemm/emitPerElementMatmul, the Triton matmul epilogue this matrix audits.
        // (shouldStayNativeOrdered does not force MATMUL back to cuBLAS under graph capture when
        // compileAll is set: refreshArgTablesForReplay's generation-counter-gated refresh already
        // covers every address a Triton MATMUL kernel reads, same as any other compiled section --
        // so compileAll admits MATMUL under capture exactly like it does without capture. This test still
        // sets the include explicitly because compiledByDefault stays false; that is unrelated to
        // capture.) compiledByDefault types (the fused bias add) still compile with the filter.
        previousTritonCompileAll = Nd4j.getEnvironment().tritonCompileAll();
        previousTritonIncludeTypes = Nd4j.getEnvironment().tritonIncludeTypes();
        Nd4j.getEnvironment().setTritonCompileAll(true);
        Nd4j.getEnvironment().setTritonIncludeTypes("MATMUL");
    }

    @AfterEach
    void tearDown() {
        Nd4j.getEnvironment().allowHelpers(previousHelpers);
        Nd4j.getEnvironment().setTritonCompileAll(previousTritonCompileAll);
        Nd4j.getEnvironment().setTritonIncludeTypes(previousTritonIncludeTypes);
    }

    static Stream<Arguments> betaLaneCases() {
        Stream.Builder<Arguments> cases = Stream.builder();
        for (LaneUnderTest lane : LANES) {
            for (double alpha : ALPHAS) {
                for (double beta : BETAS) {
                    for (boolean fused : FUSED) {
                        cases.add(Arguments.of(lane, alpha, beta, fused));
                    }
                }
            }
        }
        return cases.build();
    }

    /** Does this lane's current capability grant admit this beta? Mirrors the lane roster javadoc
     *  above exactly -- update together if either changes. */
    private static boolean admitsBeta(LaneUnderTest lane, double beta) {
        // Every advertised lane now consumes the shared typed epilogue. A
        // missing precision barrier or vendor compiler hook is a regression,
        // not permission for this matrix to accept supplied/native execution.
        return true;
    }

    @ParameterizedTest(name = "{0} alpha={1} beta={2} fused={3}")
    @MethodSource("betaLaneCases")
    @DisplayName("matmul beta admission is gated exactly by the shared MatmulContract capability per lane")
    void betaAdmissionMatchesContractCapability(LaneUnderTest lane, double alpha, double beta, boolean fused) {
        lane.requireRunnable();
        String ctx = String.format("%s alpha=%s beta=%s fused=%s", lane, alpha, beta, fused);

        long[] xShape = {M, K};
        long[] yShape = {K, N};
        long[] outShape = {M, N};

        boolean previousDsp = InferenceSession.isDynamicShapePlanEnabled();
        try {
            Nd4j.getRandom().setSeed(seedFor(ctx));
            Map<String, INDArray> inputs = new LinkedHashMap<>();
            inputs.put("x", Nd4j.rand(DataType.FLOAT, xShape).subi(0.5));
            inputs.put("y", Nd4j.rand(DataType.FLOAT, yShape).subi(0.5));
            if (fused) {
                inputs.put("bias", Nd4j.rand(DataType.FLOAT, outShape).subi(0.5));
            }

            InferenceSession.setDynamicShapePlanEnabled(false);
            INDArray expected;
            try (SameDiff reference = graphFor(alpha, beta, fused, xShape, yShape, outShape)) {
                expected = reference.output(inputs, "out").get("out").dup();
            }
            assertArrayEquals(outShape, expected.shape(), ctx + ": native output shape");

            // Native converts the raw DOUBLE argument to the FLOAT32
            // accumulator BEFORE beta*zero. Finite DOUBLE overflow is NaN too.
            boolean nonFiniteBeta = !Float.isFinite((float) beta);
            boolean admitted = admitsBeta(lane, beta);
            // beta never widens the bound: DSP's pre-zero guarantee makes beta * zPrior exactly
            // beta * 0, never a real accumulated value.
            INDArray bound = nonFiniteBeta ? null
                    : fused ? MatmulContractionBound.bound(inputs.get("x"), inputs.get("y"), alpha, inputs.get("bias"))
                    : MatmulContractionBound.bound(inputs.get("x"), inputs.get("y"), alpha);

            InferenceSession.setDynamicShapePlanEnabled(true);
            try (DspDiagnostics.Scope diagScope = lane == LaneUnderTest.VULKAN
                    ? DspDiagnostics.scope(DspDiagnostics.GRAPH_REPLAY) : null;
                 SameDiff sd = graphFor(alpha, beta, fused, xShape, yShape, outShape)) {
                if (diagScope != null) {
                    DspDiagnostics.clear();
                }
                sd.setDspAutoCompileEnabled(true);
                sd.setDspNativeAutoCompileEnabled(true);
                sd.setGraphExecutionMode(lane.mode);
                INDArray actual = laneOutput(sd, inputs);

                assertEquals(expected.dataType(), actual.dataType(), ctx + ": output dtype");
                assertArrayEquals(outShape, actual.shape(), ctx + ": output shape");

                DspHandle handle = sd.dsp();
                if (admitted) {
                    // VULKAN's RanInLaneStrategy is DIAGNOSTICS_BACKEND_EVENT (no segmentCompiledBackend
                    // tag exists for it) -- it needs a real DspDiagnostics JSON report; every other
                    // strategy ignores this argument (see LaneUnderTest#assertEmittedInLane).
                    String diagnosticJson = lane == LaneUnderTest.VULKAN
                            ? NativeOpsHolder.getInstance().getDeviceNativeOps().dspDiagGetJsonReport()
                            : null;
                    lane.assertEmittedInLane(handle, "matmul", diagnosticJson, ctx);
                } else {
                    lane.assertSuppliedNative(handle, "matmul", ctx);
                }

                if (nonFiniteBeta) {
                    assertAllNaN(expected, ctx + ": native reference");
                    assertAllNaN(actual, ctx + ": DSP result under " + lane);
                } else if (admitted) {
                    MatmulContractionBound.assertWithin(ctx, expected, actual, bound);
                } else {
                    assertArrayEquals(bits(expected), bits(actual),
                            ctx + ": native-declined slot diverged from native eager. expected=" + expected
                                    + " actual=" + actual);
                }
            }
        } finally {
            InferenceSession.setDynamicShapePlanEnabled(previousDsp);
        }
    }

    static Stream<LaneUnderTest> availableLanes() {
        return Stream.of(LANES);
    }

    /**
     * beta=0.0 and beta=-0.0 must be indistinguishable at the DSP output on every lane, admitted or
     * not: {@code gemmBetaEpilogueConstant} treats both as "beta inactive" before any capability
     * check runs at all (0.0 == -0.0 under IEEE ==), and even where a composed epilogue would add
     * the constant explicitly, {@code x + -0 == x} is an exact identity. This is the direct,
     * output-level check for that exactness -- not just a side effect of the bound-based check
     * above, which tolerates rounding and would not by itself catch a spurious sign flip.
     */
    @ParameterizedTest(name = "{0}")
    @MethodSource("availableLanes")
    @DisplayName("beta=0.0 and beta=-0.0 produce raw-bit identical DSP output on every lane")
    void signedZeroBetaIsExactlyElided(LaneUnderTest lane) {
        lane.requireRunnable();
        String ctx = lane + " beta sign-of-zero";
        long[] xShape = {M, K};
        long[] yShape = {K, N};
        long[] outShape = {M, N};
        double alpha = -0.5;

        boolean previousDsp = InferenceSession.isDynamicShapePlanEnabled();
        try {
            InferenceSession.setDynamicShapePlanEnabled(true);
            Nd4j.getRandom().setSeed(seedFor(ctx));
            Map<String, INDArray> inputs = new LinkedHashMap<>();
            inputs.put("x", Nd4j.rand(DataType.FLOAT, xShape).subi(0.5));
            inputs.put("y", Nd4j.rand(DataType.FLOAT, yShape).subi(0.5));

            INDArray plusZero;
            try (SameDiff sd = graphFor(alpha, 0.0, false, xShape, yShape, outShape)) {
                sd.setDspAutoCompileEnabled(true);
                sd.setDspNativeAutoCompileEnabled(true);
                sd.setGraphExecutionMode(lane.mode);
                plusZero = laneOutput(sd, inputs);
            }
            INDArray minusZero;
            try (SameDiff sd = graphFor(alpha, -0.0, false, xShape, yShape, outShape)) {
                sd.setDspAutoCompileEnabled(true);
                sd.setDspNativeAutoCompileEnabled(true);
                sd.setGraphExecutionMode(lane.mode);
                minusZero = laneOutput(sd, inputs);
            }
            assertArrayEquals(bits(plusZero), bits(minusZero),
                    ctx + ": beta=0.0 and beta=-0.0 produced different raw bits -- both must be elided "
                            + "identically (x + -0 == x is an exact identity, and beta*0 is -0 only for a "
                            + "negative beta, never from a zero one).");
        } finally {
            InferenceSession.setDynamicShapePlanEnabled(previousDsp);
        }
    }

    /**
     * Contraction-barrier pin: alpha=0.5, beta=2.0, and a GEMM accumulator that is a single tiny negative subnormal
     * ({@code -Float.MIN_VALUE}) so {@code round(acc * alpha)} underflows to {@code -0} under
     * round-to-nearest (the exact product is half a ULP below the smallest subnormal magnitude).
     * Native's two separately-rounded epilogue steps ({@code matmulMultiply} then the beta step,
     * matmul.h:55-64 -- {@code volatile} on CPU, {@code fma(a, b, -0)} on CUDA, specifically to
     * block contraction with the following step) give {@code (-0) + (+0) == +0} exactly: adding a
     * positive beta's {@code beta * 0.0 == +0} contribution to a {@code -0} left operand is
     * {@code +0} under IEEE 754 (only {@code (-0) + (-0) == -0}). A lane that instead contracts
     * {@code input(0)*scalarParam(0) + scalarParam(1)} into one fused multiply-add computes
     * {@code fma(acc, alpha, betaConstant)} on the <em>unrounded</em> exact product
     * {@code acc * alpha}, which is still an exact negative value before the single final
     * rounding, so the fma's result keeps the sign and underflows to {@code -0}, not {@code +0} --
     * this is exactly the divergence {@code ContractTemplates.h}'s no-contraction rule and
     * Vulkan's {@code NoContraction} decoration / StableHLO's {@code optimization_barrier} exist to
     * prevent. Pins both sides directly: native must be {@code +0.0f} (not just "close to zero"),
     * and every lane that admits this beta must match that bit pattern exactly.
     */
    @ParameterizedTest(name = "{0}")
    @MethodSource("availableLanes")
    @DisplayName("alpha*acc underflow-to-(-0) must not survive a contracted beta step: native and every admitting lane give +0.0f, never -0.0f")
    void contractionBarrierUnderflowSignIsExact(LaneUnderTest lane) {
        lane.requireRunnable();
        String ctx = lane + " contraction-barrier underflow-to-zero sign";
        long[] xShape = {M, K};
        long[] yShape = {K, N};
        long[] outShape = {M, N};
        double alpha = 0.5;
        double beta = 2.0;

        boolean previousDsp = InferenceSession.isDynamicShapePlanEnabled();
        try {
            // Every (i, j) accumulator reduces to a single nonzero term: x[i,0] * y[0,j] + 0 + ...
            // + 0 == -Float.MIN_VALUE * 1.0f == -Float.MIN_VALUE -- no K-summation order ambiguity,
            // and a tiny negative subnormal whose product with alpha=0.5 underflows to -0 under
            // round-to-nearest on every backend.
            INDArray x = Nd4j.zeros(DataType.FLOAT, xShape);
            for (int i = 0; i < M; i++) {
                x.putScalar(new long[]{i, 0}, -Float.MIN_VALUE);
            }
            INDArray y = Nd4j.zeros(DataType.FLOAT, yShape);
            for (int j = 0; j < N; j++) {
                y.putScalar(new long[]{0, j}, 1.0);
            }
            Map<String, INDArray> inputs = new LinkedHashMap<>();
            inputs.put("x", x);
            inputs.put("y", y);

            InferenceSession.setDynamicShapePlanEnabled(false);
            INDArray expected;
            try (SameDiff reference = graphFor(alpha, beta, false, xShape, yShape, outShape)) {
                expected = reference.output(inputs, "out").get("out").dup();
            }
            int[] expectedBits = bits(expected);
            for (int i = 0; i < expectedBits.length; i++) {
                assertEquals(0, expectedBits[i],
                        ctx + ": native reference element " + i + " must be +0.0f exactly (raw bits 0), "
                                + "got raw bits " + expectedBits[i] + " (value " + expected.getFloat(i) + ")");
            }

            boolean admitted = admitsBeta(lane, beta);
            InferenceSession.setDynamicShapePlanEnabled(true);
            try (DspDiagnostics.Scope diagScope = lane == LaneUnderTest.VULKAN
                    ? DspDiagnostics.scope(DspDiagnostics.GRAPH_REPLAY) : null;
                 SameDiff sd = graphFor(alpha, beta, false, xShape, yShape, outShape)) {
                if (diagScope != null) {
                    DspDiagnostics.clear();
                }
                sd.setDspAutoCompileEnabled(true);
                sd.setDspNativeAutoCompileEnabled(true);
                sd.setGraphExecutionMode(lane.mode);
                INDArray actual = laneOutput(sd, inputs);

                DspHandle handle = sd.dsp();
                if (admitted) {
                    String diagnosticJson = lane == LaneUnderTest.VULKAN
                            ? NativeOpsHolder.getInstance().getDeviceNativeOps().dspDiagGetJsonReport()
                            : null;
                    lane.assertEmittedInLane(handle, "matmul", diagnosticJson, ctx);
                } else {
                    lane.assertSuppliedNative(handle, "matmul", ctx);
                }

                assertArrayEquals(expectedBits, bits(actual),
                        ctx + ": expected every element to be the raw-bit +0.0f native gives (the "
                                + "contraction-barrier requirement -- alpha and beta must be separately "
                                + "rounded, never fused into one multiply-add), got " + actual);
            }
        } finally {
            InferenceSession.setDynamicShapePlanEnabled(previousDsp);
        }
    }

    /**
     * Denormal-preservation pin: a GEMM accumulator that is itself a representable, non-underflowing subnormal float must
     * survive the matmul epilogue bit-for-bit on every lane -- never silently flushed to zero by
     * an FTZ shader/kernel build. Native's {@code SERIAL_FMA} domain uses {@code __fmaf_ieee_rn}
     * (matmul.h), which never flushes subnormals even under an FTZ compile; a lane missing the
     * equivalent guarantee (Vulkan without the {@code SPV_KHR_float_controls DenormPreserve}
     * execution mode enabled for fp32) would zero this value instead of carrying it through.
     * alpha=1.0 and beta=0.0 isolate the check to the raw contraction + narrow path, with no
     * alpha/beta rounding of its own to confound the result -- the separate underflow-sign
     * scenario is {@link #contractionBarrierUnderflowSignIsExact}, above.
     */
    @ParameterizedTest(name = "{0}")
    @MethodSource("availableLanes")
    @DisplayName("a representable subnormal accumulator survives the matmul epilogue bit-exact, never flushed to zero")
    void subnormalAccumulatorSurvivesEpilogue(LaneUnderTest lane) {
        lane.requireRunnable();
        String ctx = lane + " subnormal accumulator survival";
        long[] xShape = {M, K};
        long[] yShape = {K, N};
        long[] outShape = {M, N};
        double alpha = 1.0;
        double beta = 0.0;
        // 16 * Float.MIN_VALUE is still subnormal (well below Float.MIN_NORMAL) but exactly
        // representable, and large enough that multiplying by alpha=1.0 does not itself underflow
        // further -- isolating "was this subnormal flushed to zero" from the separate
        // underflow-to-zero-sign scenario pinned above.
        float subnormal = 16.0f * Float.MIN_VALUE;

        boolean previousDsp = InferenceSession.isDynamicShapePlanEnabled();
        try {
            INDArray x = Nd4j.zeros(DataType.FLOAT, xShape);
            for (int i = 0; i < M; i++) {
                x.putScalar(new long[]{i, 0}, subnormal);
            }
            INDArray y = Nd4j.zeros(DataType.FLOAT, yShape);
            for (int j = 0; j < N; j++) {
                y.putScalar(new long[]{0, j}, 1.0);
            }
            Map<String, INDArray> inputs = new LinkedHashMap<>();
            inputs.put("x", x);
            inputs.put("y", y);

            InferenceSession.setDynamicShapePlanEnabled(false);
            INDArray expected;
            try (SameDiff reference = graphFor(alpha, beta, false, xShape, yShape, outShape)) {
                expected = reference.output(inputs, "out").get("out").dup();
            }
            float[] expectedValues = expected.dup().data().asFloat();
            for (int i = 0; i < expectedValues.length; i++) {
                assertEquals(subnormal, expectedValues[i],
                        ctx + ": native reference element " + i + " lost the subnormal accumulator "
                                + "(got " + expectedValues[i] + ", expected the representable subnormal "
                                + subnormal + ")");
            }

            boolean admitted = admitsBeta(lane, beta);
            InferenceSession.setDynamicShapePlanEnabled(true);
            try (DspDiagnostics.Scope diagScope = lane == LaneUnderTest.VULKAN
                    ? DspDiagnostics.scope(DspDiagnostics.GRAPH_REPLAY) : null;
                 SameDiff sd = graphFor(alpha, beta, false, xShape, yShape, outShape)) {
                if (diagScope != null) {
                    DspDiagnostics.clear();
                }
                sd.setDspAutoCompileEnabled(true);
                sd.setDspNativeAutoCompileEnabled(true);
                sd.setGraphExecutionMode(lane.mode);
                INDArray actual = laneOutput(sd, inputs);

                DspHandle handle = sd.dsp();
                if (admitted) {
                    String diagnosticJson = lane == LaneUnderTest.VULKAN
                            ? NativeOpsHolder.getInstance().getDeviceNativeOps().dspDiagGetJsonReport()
                            : null;
                    lane.assertEmittedInLane(handle, "matmul", diagnosticJson, ctx);
                } else {
                    lane.assertSuppliedNative(handle, "matmul", ctx);
                }

                assertArrayEquals(bits(expected), bits(actual),
                        ctx + ": lane output diverged from the native subnormal reference -- a "
                                + "subnormal accumulator must never be silently flushed to zero "
                                + "(SPV_KHR_float_controls DenormPreserve on Vulkan; __fmaf_ieee_rn "
                                + "parity on every other lane). expected=" + expected + " actual=" + actual);
            }
        } finally {
            InferenceSession.setDynamicShapePlanEnabled(previousDsp);
        }
    }

    private static SameDiff graphFor(double alpha, double beta, boolean fused, long[] xShape, long[] yShape,
                                      long[] outShape) {
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.FLOAT, xShape);
        SDVariable y = sd.placeHolder("y", DataType.FLOAT, yShape);
        SDVariable product = new Mmul(sd, x, y, alpha, beta, false, false).outputVariable();
        if (fused) {
            SDVariable bias = sd.placeHolder("bias", DataType.FLOAT, outShape);
            sd.nn().relu(product.add(bias), 0.0).rename("out");
        } else {
            product.rename("out");
        }
        sd.setOutputs("out");
        return sd;
    }

    private static void assertAllNaN(INDArray array, String context) {
        float[] values = array.dup().data().asFloat();
        for (int i = 0; i < values.length; i++) {
            assertTrue(Float.isNaN(values[i]), context + ": element " + i + " is " + values[i]
                    + ", expected NaN (beta*0 is NaN for a NaN or +-infinite beta, poisoning every output "
                    + "element)");
        }
    }

    /**
     * DSP output from a real compiled-lane execution. The call that first compiles a segment only
     * commits that call's warmup output and runs the compiled artifact from the next call on (see
     * {@code KernelSpecLaneRowParityTest}'s class javadoc), and every {@link LaneUnderTest} proof
     * requires a post-freeze execution -- a single {@code sd.output()} would compare native warmup
     * output and never exercise the lane at all.
     */
    private static INDArray laneOutput(SameDiff sd, Map<String, INDArray> inputs) {
        INDArray out = null;
        for (int call = 0; call < LANE_CALLS; call++) {
            out = sd.output(inputs, "out").get("out").dup();
        }
        return out;
    }

    private static long seedFor(String ctx) {
        return 2026101800L + (ctx.hashCode() & 0x7fffffffL);
    }

    private static int[] bits(INDArray array) {
        float[] values = array.dup().data().asFloat();
        int[] bits = new int[values.length];
        for (int i = 0; i < values.length; i++) {
            bits[i] = Float.floatToRawIntBits(values[i]);
        }
        return bits;
    }
}
