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
package org.eclipse.deeplearning4j.nd4j.ops;

import org.eclipse.deeplearning4j.nd4j.autodiff.samediff.KernelCatalogComparison;
import org.eclipse.deeplearning4j.nd4j.linalg.mixed.HelperEngineTiming;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.parallel.Isolated;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.api.ops.impl.scalar.PRelu;
import org.nd4j.linalg.api.ops.impl.transforms.custom.FusedGELUBp;
import org.nd4j.linalg.api.ops.impl.transforms.custom.SiLU;
import org.nd4j.linalg.api.ops.impl.transforms.custom.SiLUBp;
import org.nd4j.linalg.api.ops.impl.transforms.gradient.EluBp;
import org.nd4j.linalg.api.ops.impl.transforms.gradient.SeluBp;
import org.nd4j.linalg.api.ops.impl.transforms.gradient.SigmoidDerivative;
import org.nd4j.linalg.api.ops.impl.transforms.gradient.SoftPlusBp;
import org.nd4j.linalg.api.ops.impl.transforms.gradient.TanhDerivative;
import org.nd4j.linalg.api.ops.impl.transforms.same.Cube;
import org.nd4j.linalg.api.ops.impl.transforms.strict.ELU;
import org.nd4j.linalg.api.ops.impl.transforms.strict.Exp;
import org.nd4j.linalg.api.ops.impl.transforms.strict.GELU;
import org.nd4j.linalg.api.ops.impl.transforms.strict.Mish;
import org.nd4j.linalg.api.ops.impl.transforms.strict.SELU;
import org.nd4j.linalg.api.ops.impl.transforms.strict.Sigmoid;
import org.nd4j.linalg.api.ops.impl.transforms.strict.SoftPlus;
import org.nd4j.linalg.api.ops.impl.transforms.strict.Swish;
import org.nd4j.linalg.factory.Environment;
import org.nd4j.linalg.factory.Nd4j;

import java.util.function.Supplier;

import static org.eclipse.deeplearning4j.nd4j.linalg.mixed.OneDnnVendorDomains.CUBE_FORWARD;
import static org.eclipse.deeplearning4j.nd4j.linalg.mixed.OneDnnVendorDomains.ELU_BACKWARD;
import static org.eclipse.deeplearning4j.nd4j.linalg.mixed.OneDnnVendorDomains.ELU_FORWARD;
import static org.eclipse.deeplearning4j.nd4j.linalg.mixed.OneDnnVendorDomains.SOFTPLUS_BACKWARD;
import static org.eclipse.deeplearning4j.nd4j.linalg.mixed.OneDnnVendorDomains.SOFTPLUS_FORWARD;
import static org.eclipse.deeplearning4j.nd4j.linalg.mixed.OneDnnVendorDomains.within;
import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Alias and edge-grid tests for the CPU oneDNN eltwise helpers: the ELEMENTWISE/1 activation rows (elu,
 * softplus), the ELEMENTWISE_BINARY/1 activation-gradient rows (elu_bp, softplus_bp) and the repeated-multiplication
 * UNARY_MATH row behind {@code cube}, all registered from platform/mkldnn/onednnOps.cpp and executed by
 * onednnPrimitives.cpp.
 *
 * <p>The in-place alias (the output aliasing the input, or the gradient output aliasing dL/dz) takes the same vendor
 * path as the out-of-place call. No operand value declines a call: the helper runs the vendor for every value, and the
 * native op computes a call only when no vendor kernel exists for it.
 *
 * <p>Every op with a oneDNN row is covered twice. An in-domain probe (the edge grid with each element outside the
 * op's domain replaced by 1) runs the op twice with identical input values -- once writing to a fresh output, once
 * in place -- and asserts that the oneDNN helper ran both calls and that the two results are equal bit for bit
 * (never a tolerance: a tolerance would hide exactly the aliasing-dependent divergence this test exists to catch).
 * The full edge grid (NaN, infinities, signed zeros, subnormals, the exp-clamp tails) runs on the vendor too: the
 * helper runs both calls, the in-place and out-of-place results are equal bit for bit, and each equals the native
 * result (helpers off) through {@link KernelCatalogComparison#assertDelegationMatchesNative}, bit-exact unless the row
 * declares a vendor bound.
 *
 * <p>The helper-ran signal is the native op-timing tracker's {@code HelperPct} and {@code HelperEngines} columns
 * (graph/profiling/OpTimingTracker.h), read through {@link HelperEngineTiming}. Without it the bit-exact comparison
 * alone cannot tell "aliasing is handled correctly" from "capability() declined everything and both calls ran
 * native": the two produce identical output.
 *
 * <p>{@code cube} additionally gets a helper-on against helper-off bit-exact comparison: the vendor
 * {@code (x * x) * x} binary_mul composition must equal native bit for bit, which the alias comparison (vendor
 * against vendor) cannot show.
 *
 * <p>The exp-family rows whose vendor kernel leaves native's result at the exp floor, the exp clamp or a cancellation
 * band ({@code sigmoid}, {@code sigmoid_bp}, {@code silu}, {@code silu_bp}, {@code fused_gelu_bp}, and the legacy
 * transforms {@code gelu}, {@code swish}, {@code mish}, {@code exp}) each run the full edge grid on the vendor and
 * equal native through the row's declared bound: onednnPrimitives.cpp recomputes natively every element outside the
 * vendor's trusted band. Legacy transforms record their helper row by the helper's own name, so their admission is
 * read through {@link HelperEngineTiming#legacyHelperRanOn}. {@code tanh} and {@code tanh_bp} run the edge grid too,
 * exact-only: the vendor result stands only at |x| >= 10 and the infinities, where both sides are exactly +-1 or dLdz
 * times zero, and every other element is native's.
 *
 * <p>{@code sigmoid} runs on oneDNN's eltwise_logistic row and {@code prelu} on its prelu row. {@code selu} and
 * {@code selu_bp} have no oneDNN row (onednnOps.cpp registers none for them: selu_bp is eltwise_backward plus a
 * trailing scale, two vendor primitives for one op), so both calls run natively. Their tests pin that no oneDNN helper runs and that
 * the native result is itself independent of in-place dispatch.
 */
@Isolated("Toggles the process-wide helper switch and the native op-timing tracker singleton")
public class OneDnnHelperAliasParityTest {

    private static <T> T withHelpers(boolean helpers, Supplier<T> body) {
        Environment env = Nd4j.getEnvironment();
        boolean previous = env.helpersAllowed();
        env.allowHelpers(helpers);
        try {
            return body.get();
        } finally {
            env.allowHelpers(previous);
        }
    }

    private static void withHelpersOn(Runnable body) {
        withHelpers(true, () -> {
            body.run();
            return null;
        });
    }

    /**
     * Edge values: the exp-clamp tail around +-87/88, the subnormal threshold, the band around zero, zero and signed
     * zero, plus the non-finite values. The full set runs on the vendor; the in-domain probes narrow it with
     * {@code within}.
     */
    private static float[] probe() {
        return new float[]{
                0f, -0f, 1f, -1f, 0.5f, -0.5f, 2f, -2f, 10f, -10f, 42f, -42f,
                86f, -86f, 87f, -87f, 88f, -88f, 1000f, -1000f,
                Float.MIN_VALUE, -Float.MIN_VALUE, Float.MIN_NORMAL, -Float.MIN_NORMAL,
                Float.MAX_VALUE, -Float.MAX_VALUE, 3e38f, -3e38f,
                Float.POSITIVE_INFINITY, Float.NEGATIVE_INFINITY, Float.NaN
        };
    }

    /** A real [1, n] row: prelu's alpha contract reads the input's dims after its first (prelu.cpp
     *  preluAlphaShape requires rank >= 2), and every elementwise helper admits rank 2. */
    private static INDArray rowVector(float[] values) {
        return Nd4j.create(values).reshape(1, values.length).castTo(DataType.FLOAT);
    }

    private static void assertBitExact(INDArray expected, INDArray actual, String what) {
        assertArrayEquals(expected.shape(), actual.shape(), what + ": shape mismatch");
        float[] e = expected.dup('c').data().asFloat();
        float[] a = actual.dup('c').data().asFloat();
        assertEquals(e.length, a.length, what + ": length mismatch");
        StringBuilder mismatches = new StringBuilder();
        int count = 0;
        for (int i = 0; i < e.length; i++) {
            if (Float.floatToRawIntBits(e[i]) != Float.floatToRawIntBits(a[i])) {
                if (count < 10) {
                    mismatches.append("\n  [").append(i).append("] expected=").append(e[i])
                            .append(" (0x").append(Integer.toHexString(Float.floatToRawIntBits(e[i]))).append(")")
                            .append(" actual=").append(a[i])
                            .append(" (0x").append(Integer.toHexString(Float.floatToRawIntBits(a[i]))).append(')');
                }
                count++;
            }
        }
        assertEquals(0, count, what + ": " + count + " of " + e.length + " elements differ" + mismatches);
    }

    // ------------------------------------------------------------------------------------------
    // Running one op out of place and in place, and what ran it
    // ------------------------------------------------------------------------------------------

    /** A forward op: {@code z} is the output, or null for a fresh output. */
    private interface ForwardOp {
        INDArray exec(INDArray x, INDArray z);
    }

    /** A gradient op: {@code gradI} is the gradient output, or null for a fresh output. */
    private interface BackwardOp {
        INDArray exec(INDArray x, INDArray gradO, INDArray gradI);
    }

    private static final ForwardOp ELU_OP = (x, z) -> Nd4j.exec(new ELU(x, z))[0];
    private static final ForwardOp SELU_OP = (x, z) -> Nd4j.exec(new SELU(x, z))[0];
    private static final ForwardOp SIGMOID_OP = (x, z) -> Nd4j.exec(new Sigmoid(x, z))[0];
    private static final ForwardOp SOFTPLUS_OP = (x, z) -> Nd4j.exec(new SoftPlus(x, z))[0];
    private static final ForwardOp CUBE_OP = (x, z) -> Nd4j.exec(new Cube(x, z))[0];
    private static final BackwardOp ELU_BP_OP = (x, g, out) -> Nd4j.exec(new EluBp(x, g, out, ELU.DEFAULT_ALPHA))[0];
    private static final BackwardOp SELU_BP_OP = (x, g, out) -> Nd4j.exec(new SeluBp(x, g, out))[0];
    private static final BackwardOp SOFTPLUS_BP_OP = (x, g, out) -> Nd4j.exec(new SoftPlusBp(x, g, out))[0];
    private static final ForwardOp SILU_OP = (x, z) -> Nd4j.exec(new SiLU(x, z))[0];
    private static final BackwardOp SIGMOID_BP_OP =
            (x, g, out) -> Nd4j.exec(new SigmoidDerivative(x, g, out != null ? out : x.ulike()))[0];
    private static final BackwardOp SILU_BP_OP = (x, g, out) -> Nd4j.exec(new SiLUBp(x, g, out))[0];
    private static final BackwardOp FUSED_GELU_BP_OP = (x, g, out) -> Nd4j.exec(new FusedGELUBp(x, g, out))[0];
    // Legacy transforms: an explicit output, as DerivedDelegationHelperParityTest.legacyTransform passes.
    private static final ForwardOp GELU_OP = (x, z) -> Nd4j.exec(new GELU(x, z != null ? z : x.ulike()));
    private static final ForwardOp MISH_OP = (x, z) -> Nd4j.exec(new Mish(x, z != null ? z : x.ulike()));
    private static final ForwardOp EXP_OP = (x, z) -> Nd4j.exec(new Exp(x, z != null ? z : x.ulike()));
    /** SWISH's generic beta (neither SILU's 1 nor GELU_SIGMOID's 1.702), so the SWISH row runs. */
    private static final double SWISH_BETA = 0.5;
    private static final ForwardOp SWISH_OP =
            (x, z) -> Nd4j.exec(new Swish(x, z != null ? z : x.ulike(), SWISH_BETA));
    /** The declarable tanh (eltwise_tanh's ELEMENTWISE/1 row), not the legacy transform_strict/Tanh. */
    private static final ForwardOp TANH_OP = (x, z) -> Nd4j.exec(DynamicCustomOp.builder("tanh").addInputs(x)
            .addOutputs(z != null ? z : x.ulike()).build())[0];
    private static final BackwardOp TANH_BP_OP =
            (x, g, out) -> Nd4j.exec(new TanhDerivative(x, g, out != null ? out : x.ulike()))[0];

    /** The two results of one op over identical input values, and whether the oneDNN helper ran each call. */
    private static final class AliasRun {
        INDArray[] inputs;
        INDArray outOfPlace;
        INDArray inPlace;
        boolean outOfPlaceOnOneDnn;
        boolean inPlaceOnOneDnn;
    }

    /** Runs {@code op} on {@code x} into a fresh output, then in place over its own input, timing each call alone. */
    private static AliasRun runForward(String opName, ForwardOp op, INDArray x) {
        AliasRun run = new AliasRun();
        run.inputs = new INDArray[]{x.dup()};
        run.outOfPlaceOnOneDnn = HelperEngineTiming.observe(opName, () -> run.outOfPlace = op.exec(x.dup(), null))
                .ranOn(HelperEngineTiming.ONEDNN);
        INDArray inPlace = x.dup();
        run.inPlaceOnOneDnn = HelperEngineTiming.observe(opName, () -> run.inPlace = op.exec(inPlace, inPlace))
                .ranOn(HelperEngineTiming.ONEDNN);
        return run;
    }

    /** Runs {@code op} on (x, gradO) into a fresh output, then with the gradient output aliasing gradO. */
    private static AliasRun runBackward(String opName, BackwardOp op, INDArray x, INDArray gradO) {
        AliasRun run = new AliasRun();
        run.inputs = new INDArray[]{x.dup(), gradO.dup()};
        run.outOfPlaceOnOneDnn = HelperEngineTiming
                .observe(opName, () -> run.outOfPlace = op.exec(x.dup(), gradO.dup(), null))
                .ranOn(HelperEngineTiming.ONEDNN);
        INDArray gradI = gradO.dup();
        run.inPlaceOnOneDnn = HelperEngineTiming.observe(opName, () -> run.inPlace = op.exec(x.dup(), gradI, gradI))
                .ranOn(HelperEngineTiming.ONEDNN);
        return run;
    }

    /** {@link #runForward} for a legacy transform, whose helper row is named by the helper itself. */
    private static AliasRun runLegacyForward(ForwardOp op, INDArray x) {
        AliasRun run = new AliasRun();
        run.inputs = new INDArray[]{x.dup()};
        run.outOfPlaceOnOneDnn = HelperEngineTiming.legacyHelperRanOn(HelperEngineTiming.ONEDNN,
                () -> run.outOfPlace = op.exec(x.dup(), null));
        INDArray inPlace = x.dup();
        run.inPlaceOnOneDnn = HelperEngineTiming.legacyHelperRanOn(HelperEngineTiming.ONEDNN,
                () -> run.inPlace = op.exec(inPlace, inPlace));
        return run;
    }

    private static INDArray nativeForward(ForwardOp op, INDArray x) {
        return withHelpers(false, () -> op.exec(x.dup(), null));
    }

    private static INDArray nativeBackward(BackwardOp op, INDArray x, INDArray gradO) {
        return withHelpers(false, () -> op.exec(x.dup(), gradO.dup(), null));
    }

    /** The oneDNN helper ran both calls, and the in-place result equals the out-of-place one bit for bit. */
    private static void assertAliasBitExactAndHelperRan(String op, AliasRun run) {
        assertTrue(run.outOfPlaceOnOneDnn, op + ": expected the oneDNN helper to run the out-of-place call");
        assertTrue(run.inPlaceOnOneDnn, op + ": expected the oneDNN helper to run the in-place call");
        assertBitExact(run.outOfPlace, run.inPlace, op + ": the result must be a pure function of the input values, "
                + "independent of in-place/out-of-place dispatch");
    }

    /**
     * The oneDNN helper ran both calls over the full edge grid. The in-place and out-of-place results are equal bit for
     * bit, and each equals the native result (helpers off) through {@link KernelCatalogComparison}: bit-exact unless
     * the row declares a vendor bound.
     */
    private static void assertEdgeGridRunsOnVendor(String op, AliasRun run, INDArray nativeResult) {
        assertTrue(run.outOfPlaceOnOneDnn, op + ": expected the oneDNN helper to run the out-of-place edge-grid call");
        assertTrue(run.inPlaceOnOneDnn, op + ": expected the oneDNN helper to run the in-place edge-grid call");
        assertBitExact(run.outOfPlace, run.inPlace, op + ": the edge-grid result must be a pure function of the input "
                + "values, independent of in-place/out-of-place dispatch");
        KernelCatalogComparison.assertDelegationMatchesNative("oneDNN", op, op + " edge grid out of place",
                run.inputs, nativeResult, run.outOfPlace);
        KernelCatalogComparison.assertDelegationMatchesNative("oneDNN", op, op + " edge grid in place",
                run.inputs, nativeResult, run.inPlace);
    }

    /** No oneDNN helper ran either call (the op has no oneDNN row), and the native results agree bit for bit. */
    private static void assertAliasBitExactAndRunsNatively(String op, AliasRun run) {
        assertFalse(run.outOfPlaceOnOneDnn, op + ": no oneDNN helper may run the out-of-place call");
        assertFalse(run.inPlaceOnOneDnn, op + ": no oneDNN helper may run the in-place call");
        assertBitExact(run.outOfPlace, run.inPlace, op + ": the native result must be independent of in-place "
                + "dispatch");
    }

    // ------------------------------------------------------------------------------------------
    // elu / elu_bp
    // ------------------------------------------------------------------------------------------

    @Test
    void eluForwardAliasBitExactAndHelperRan() {
        withHelpersOn(() -> assertAliasBitExactAndHelperRan("elu",
                runForward("elu", ELU_OP, rowVector(within(ELU_FORWARD, probe())))));
    }

    @Test
    void eluForwardRunsTheEdgeGrid() {
        withHelpersOn(() -> {
            INDArray x = rowVector(probe());
            assertEdgeGridRunsOnVendor("elu", runForward("elu", ELU_OP, x), nativeForward(ELU_OP, x));
        });
    }

    @Test
    void eluBackwardAliasBitExactAndHelperRan() {
        withHelpersOn(() -> assertAliasBitExactAndHelperRan("elu_bp",
                runBackward("elu_bp", ELU_BP_OP, rowVector(within(ELU_BACKWARD, probe())), rowVector(probe()))));
    }

    @Test
    void eluBackwardRunsTheEdgeGrid() {
        withHelpersOn(() -> {
            INDArray x = rowVector(probe());
            INDArray gradO = rowVector(probe());
            assertEdgeGridRunsOnVendor("elu_bp", runBackward("elu_bp", ELU_BP_OP, x, gradO),
                    nativeBackward(ELU_BP_OP, x, gradO));
        });
    }

    // ------------------------------------------------------------------------------------------
    // selu / selu_bp: no oneDNN row, both calls run natively
    // ------------------------------------------------------------------------------------------

    @Test
    void seluForwardAliasBitExactAndRunsNatively() {
        withHelpersOn(() -> assertAliasBitExactAndRunsNatively("selu",
                runForward("selu", SELU_OP, rowVector(probe()))));
    }

    @Test
    void seluBackwardAliasBitExactAndRunsNatively() {
        withHelpersOn(() -> assertAliasBitExactAndRunsNatively("selu_bp",
                runBackward("selu_bp", SELU_BP_OP, rowVector(probe()), rowVector(probe()))));
    }

    // ------------------------------------------------------------------------------------------
    // sigmoid / sigmoid_bp: oneDNN's eltwise_logistic row. Below the vendor exp's zero floor (and,
    // for sigmoid_bp, on x >= 0 where d * (1 - d) cancels) onednnPrimitives.cpp recomputes natively,
    // so the whole edge grid equals native through the row's declared bound.
    // ------------------------------------------------------------------------------------------

    @Test
    void sigmoidForwardRunsTheEdgeGrid() {
        withHelpersOn(() -> {
            INDArray x = rowVector(probe());
            assertEdgeGridRunsOnVendor("sigmoid", runForward("sigmoid", SIGMOID_OP, x), nativeForward(SIGMOID_OP, x));
        });
    }

    @Test
    void sigmoidBackwardRunsTheEdgeGrid() {
        withHelpersOn(() -> {
            INDArray x = rowVector(probe());
            INDArray gradO = rowVector(probe());
            assertEdgeGridRunsOnVendor("sigmoid_bp", runBackward("sigmoid_bp", SIGMOID_BP_OP, x, gradO),
                    nativeBackward(SIGMOID_BP_OP, x, gradO));
        });
    }

    // ------------------------------------------------------------------------------------------
    // silu / gelu / swish and silu_bp / fused_gelu_bp: oneDNN's eltwise_swish rows, natively
    // recomputed below the exp floor and, for the gradients, on R = k * x >= 0 and on the
    // 1 + R * (1 - Q) cancellation band [-2.5, -0.75)
    // ------------------------------------------------------------------------------------------

    @Test
    void siluForwardRunsTheEdgeGrid() {
        withHelpersOn(() -> {
            INDArray x = rowVector(probe());
            assertEdgeGridRunsOnVendor("silu", runForward("silu", SILU_OP, x), nativeForward(SILU_OP, x));
        });
    }

    @Test
    void siluBackwardRunsTheEdgeGrid() {
        withHelpersOn(() -> {
            INDArray x = rowVector(probe());
            INDArray gradO = rowVector(probe());
            assertEdgeGridRunsOnVendor("silu_bp", runBackward("silu_bp", SILU_BP_OP, x, gradO),
                    nativeBackward(SILU_BP_OP, x, gradO));
        });
    }

    @Test
    void fusedGeluBackwardRunsTheEdgeGrid() {
        withHelpersOn(() -> {
            INDArray x = rowVector(probe());
            INDArray gradO = rowVector(probe());
            assertEdgeGridRunsOnVendor("fused_gelu_bp", runBackward("fused_gelu_bp", FUSED_GELU_BP_OP, x, gradO),
                    nativeBackward(FUSED_GELU_BP_OP, x, gradO));
        });
    }

    @Test
    void geluForwardRunsTheEdgeGrid() {
        withHelpersOn(() -> {
            INDArray x = rowVector(probe());
            assertEdgeGridRunsOnVendor("transform_strict/GELU", runLegacyForward(GELU_OP, x),
                    nativeForward(GELU_OP, x));
        });
    }

    @Test
    void swishForwardRunsTheEdgeGrid() {
        withHelpersOn(() -> {
            INDArray x = rowVector(probe());
            assertEdgeGridRunsOnVendor("transform_strict/Swish", runLegacyForward(SWISH_OP, x),
                    nativeForward(SWISH_OP, x));
        });
    }

    // ------------------------------------------------------------------------------------------
    // mish / exp: natively recomputed on x < 0 (mish's (e + 1)^2 - 1 cancels) and outside
    // [exp floor, 88) (exp; 88 itself is native's clamp value exactly)
    // ------------------------------------------------------------------------------------------

    @Test
    void mishForwardRunsTheEdgeGrid() {
        withHelpersOn(() -> {
            INDArray x = rowVector(probe());
            assertEdgeGridRunsOnVendor("transform_strict/Mish", runLegacyForward(MISH_OP, x),
                    nativeForward(MISH_OP, x));
        });
    }

    @Test
    void expForwardRunsTheEdgeGrid() {
        withHelpersOn(() -> {
            INDArray x = rowVector(probe());
            assertEdgeGridRunsOnVendor("transform_strict/Exp", runLegacyForward(EXP_OP, x), nativeForward(EXP_OP, x));
        });
    }

    // ------------------------------------------------------------------------------------------
    // tanh / tanh_bp: oneDNN's eltwise_tanh rows, exact-only -- the vendor result stands at
    // |x| >= 10 and +-inf, every other element is recomputed natively
    // ------------------------------------------------------------------------------------------

    @Test
    void tanhForwardRunsTheEdgeGrid() {
        withHelpersOn(() -> {
            INDArray x = rowVector(probe());
            assertEdgeGridRunsOnVendor("tanh", runForward("tanh", TANH_OP, x), nativeForward(TANH_OP, x));
        });
    }

    @Test
    void tanhBackwardRunsTheEdgeGrid() {
        withHelpersOn(() -> {
            INDArray x = rowVector(probe());
            INDArray gradO = rowVector(probe());
            assertEdgeGridRunsOnVendor("tanh_bp", runBackward("tanh_bp", TANH_BP_OP, x, gradO),
                    nativeBackward(TANH_BP_OP, x, gradO));
        });
    }

    // ------------------------------------------------------------------------------------------
    // softplus / softplus_bp
    // ------------------------------------------------------------------------------------------

    @Test
    void softplusForwardAliasBitExactAndHelperRan() {
        withHelpersOn(() -> assertAliasBitExactAndHelperRan("softplus",
                runForward("softplus", SOFTPLUS_OP, rowVector(within(SOFTPLUS_FORWARD, probe())))));
    }

    @Test
    void softplusForwardRunsTheEdgeGrid() {
        withHelpersOn(() -> {
            INDArray x = rowVector(probe());
            assertEdgeGridRunsOnVendor("softplus", runForward("softplus", SOFTPLUS_OP, x),
                    nativeForward(SOFTPLUS_OP, x));
        });
    }

    @Test
    void softplusBackwardAliasBitExactAndHelperRan() {
        withHelpersOn(() -> assertAliasBitExactAndHelperRan("softplus_bp",
                runBackward("softplus_bp", SOFTPLUS_BP_OP, rowVector(within(SOFTPLUS_BACKWARD, probe())),
                        rowVector(probe()))));
    }

    @Test
    void softplusBackwardRunsTheEdgeGrid() {
        withHelpersOn(() -> {
            INDArray x = rowVector(probe());
            INDArray gradO = rowVector(probe());
            assertEdgeGridRunsOnVendor("softplus_bp", runBackward("softplus_bp", SOFTPLUS_BP_OP, x, gradO),
                    nativeBackward(SOFTPLUS_BP_OP, x, gradO));
        });
    }

    // ------------------------------------------------------------------------------------------
    // cube: bit-exactness (vendor vs. native) plus the alias contract and the edge-grid run
    // ------------------------------------------------------------------------------------------

    @Test
    void cubeHelperMatchesNativeBitExact() {
        withHelpersOn(() -> {
            INDArray x = rowVector(within(CUBE_FORWARD, probe()));
            AliasRun run = runForward("cube", CUBE_OP, x);
            assertTrue(run.outOfPlaceOnOneDnn, "cube: expected the oneDNN helper to run the out-of-place call");
            assertTrue(run.inPlaceOnOneDnn, "cube: expected the oneDNN helper to run the in-place call");
            INDArray nativeResult = nativeForward(CUBE_OP, x);
            assertBitExact(nativeResult, run.outOfPlace, "cube out of place (oneDNN helper against the native functor)");
            assertBitExact(nativeResult, run.inPlace, "cube in place (oneDNN helper against the native functor)");
        });
    }

    @Test
    void cubeForwardAliasBitExactAndHelperRan() {
        withHelpersOn(() -> assertAliasBitExactAndHelperRan("cube",
                runForward("cube", CUBE_OP, rowVector(within(CUBE_FORWARD, probe())))));
    }

    @Test
    void cubeRunsTheEdgeGrid() {
        withHelpersOn(() -> {
            INDArray x = rowVector(probe());
            assertEdgeGridRunsOnVendor("cube", runForward("cube", CUBE_OP, x), nativeForward(CUBE_OP, x));
        });
    }

    // ------------------------------------------------------------------------------------------
    // prelu: oneDNN's prelu row (dnnl::prelu_forward, one FMA min(0, x) * alpha + max(0, x)). The values below
    // are the pairs on which that decomposition differs from native (x = 3e38 against alpha = -inf gives NaN
    // where native gives 3e38; x = -0 loses its sign through the 0 + -0 term), the vendor's convention, a
    // reported difference. The comparison pins the vendor's own independence of in-place dispatch on them.
    // ------------------------------------------------------------------------------------------

    @Test
    void preluForwardAliasBitExactAndHelperRan() {
        withHelpersOn(() -> {
            float[] xs = {3e38f, -3e38f, 0f, -0f, Float.POSITIVE_INFINITY, Float.NEGATIVE_INFINITY,
                    Float.NaN, -5f, 5f, -1f, 1f, -0.5f};
            float[] alphas = {Float.NEGATIVE_INFINITY, Float.POSITIVE_INFINITY, Float.NaN,
                    Float.NEGATIVE_INFINITY, 2f, -2f, -3f, 0f, -0f, Float.NaN, Float.POSITIVE_INFINITY, 0.3f};
            INDArray alpha = rowVector(alphas);
            ForwardOp prelu = (x, z) -> Nd4j.exec(new PRelu(x, z, alpha.dup(), new int[0]))[0];
            assertAliasBitExactAndHelperRan("prelu", runForward("prelu", prelu, rowVector(xs)));
        });
    }
}
