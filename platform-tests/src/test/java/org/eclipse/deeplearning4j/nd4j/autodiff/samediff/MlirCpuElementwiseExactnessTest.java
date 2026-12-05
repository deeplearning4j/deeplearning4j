/*
 *  ******************************************************************************
 *  *
 *  *
 *  * This program and the accompanying materials are made available under the
 *  * terms of the Apache License, Version 2.0 which is available at
 *  * https://www.apache.org/licenses/LICENSE-2.0.
 *  *
 *  * See the NOTICE file distributed with this work for additional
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
package org.eclipse.deeplearning4j.nd4j.autodiff.samediff;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Map;
import java.util.function.BiFunction;
import java.util.stream.Stream;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.execution.BackendPlanManager;
import org.nd4j.autodiff.samediff.execution.DspHandle;
import org.nd4j.autodiff.samediff.execution.GraphExecutionMode;
import org.nd4j.autodiff.samediff.internal.InferenceSession;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.impl.transforms.strict.Mish;
import org.nd4j.linalg.factory.Environment;
import org.nd4j.linalg.factory.Nd4j;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Element-wise ops routed through the MLIR CPU JIT (CpuIRBuilder) against eager execution, on
 * inputs that separate the eager formulas from look-alike lowerings: NaN and signed zeros (the
 * select-based relu / min / max / hardtanh / sign keep them where maximumf / minimumf would not),
 * arguments beyond sd_exp's [-88, 88] clamp, an exact zero for sd_log's epsilon substitution, and
 * mixed-sign floormod operands.
 *
 * <p>Each segment is either compiled by the MLIR CPU JIT or declined to native execution; in
 * both cases the values must match eager. Select / arithmetic ops are compared bit for bit; ops
 * that call libm (exp, log and the activations built on sd_exp / sd_log) allow one ulp.
 *
 * <p>Cases marked {@code requireCompiled} are the legacy transform-strict activations the CPU
 * builder lowers exactly (tanh, gelu, precise_gelu, erf, erfc, mish, selu, hard_sigmoid): after
 * the backend override every segment must report the MLIR CPU JIT, so a silent decline to native
 * fails the test instead of passing on eager's own values.
 */
@Tag("dsp")
class MlirCpuElementwiseExactnessTest {

    private static final String MLIR_CPU = "MLIR CPU JIT";
    private static final long[] SHAPE = {4, 10};

    private static final float[] A = {
            Float.NaN, Float.POSITIVE_INFINITY, Float.NEGATIVE_INFINITY, -0.0f, 0.0f, 100.0f, -100.0f, 88.5f,
            -88.5f, 1e-30f, -1e-30f, 0.5f, -0.5f, 1.0f, -1.0f, 2.5f,
            -2.5f, 3.0f, -3.0f, 6.5f, 7.0f, -7.0f, 0.1f, -0.1f,
            20.0f, -20.0f, 1e5f, -1e5f, 1.5f, -1.5f, 0.75f, -0.75f,
            // Cancellation near zero distinguishes fused SELU from rounded multiply/subtract.
            0x1p-24f, -0x1p-24f, 0x1p-23f, -0x1p-23f,
            0.12345f, -0.12345f, -0.001f, -0.0001f};

    private static final float[] B = {
            1.0f, -2.0f, 3.0f, 0.0f, -0.0f, 7.0f, 7.0f, -3.0f,
            Float.NaN, 0.25f, -0.25f, -0.5f, 0.5f, 2.0f, 2.0f, -1.5f,
            1.5f, -4.0f, -4.0f, 6.5f, -7.0f, 2.0f, 0.3f, -0.3f,
            -6.0f, 6.0f, 3.0f, 3.0f, Float.POSITIVE_INFINITY, -1.5f, -0.75f, 0.75f,
            1.0f, 1.0f, 1.0f, 1.0f, -1.0f, -1.0f, 0.5f, 0.5f};

    static final class ElementwiseCase {
        final String name;
        final boolean libm;
        final boolean requireCompiled;
        final BiFunction<SameDiff, SDVariable[], SDVariable> op;

        ElementwiseCase(String name, boolean libm, BiFunction<SameDiff, SDVariable[], SDVariable> op) {
            this(name, libm, false, op);
        }

        ElementwiseCase(String name, boolean libm, boolean requireCompiled,
                        BiFunction<SameDiff, SDVariable[], SDVariable> op) {
            this.name = name;
            this.libm = libm;
            this.requireCompiled = requireCompiled;
            this.op = op;
        }

        @Override
        public String toString() {
            return name;
        }
    }

    static Stream<ElementwiseCase> cases() {
        return Stream.of(
                // All twelve cases below have a standalone KernelSpec row (KernelSpecOpTable.cpp /
                // KernelSpecPilots.cpp / KernelSpecFusedMembers.cpp: RELU, relu6, lrelu, hardtanh,
                // Sign ("sign"), softsign, MaxPairwise, MinPairwise, FloorMod, Exp ("exp"),
                // Log ("log"), sigmoid) and so must compile through the lane, not pass on an eager
                // decline that would mask a real admission/emission gap.
                new ElementwiseCase("relu_cutoff_0_5", false, true, (sd, v) -> sd.nn.relu("out", v[0], 0.5)),
                new ElementwiseCase("relu6", false, true, (sd, v) -> sd.nn.relu6("out", v[0], 0.0)),
                new ElementwiseCase("leakyRelu", false, true, (sd, v) -> sd.nn.leakyRelu("out", v[0], 0.2)),
                new ElementwiseCase("hardTanh", false, true, (sd, v) -> sd.nn.hardTanh("out", v[0])),
                new ElementwiseCase("sign", false, true, (sd, v) -> sd.math.sign("out", v[0])),
                new ElementwiseCase("softsign", false, true, (sd, v) -> sd.nn.softsign("out", v[0])),
                new ElementwiseCase("max_pairwise", false, true, (sd, v) -> sd.math.max("out", v[0], v[1])),
                new ElementwiseCase("min_pairwise", false, true, (sd, v) -> sd.math.min("out", v[0], v[1])),
                new ElementwiseCase("floorMod", false, true, (sd, v) -> sd.math.floorMod("out", v[0], v[1])),
                new ElementwiseCase("exp", true, true, (sd, v) -> sd.math.exp("out", v[0])),
                new ElementwiseCase("log", true, true, (sd, v) -> sd.math.log("out", v[0])),
                // Stable primitives and their consumers must compile, not pass on an eager decline.
                new ElementwiseCase("expm1", true, true, (sd, v) -> sd.math.expm1("out", v[0])),
                new ElementwiseCase("log1p", true, true, (sd, v) -> sd.math.log1p("out", v[0])),
                new ElementwiseCase("logsigmoid", true, true, (sd, v) -> sd.nn.logSigmoid("out", v[0])),
                new ElementwiseCase("sigmoid", true, true, (sd, v) -> sd.nn.sigmoid("out", v[0])),
                new ElementwiseCase("softplus", true, true, (sd, v) -> sd.nn.softplus("out", v[0])),
                new ElementwiseCase("elu", true, true, (sd, v) -> sd.nn.elu("out", v[0])),
                // Legacy transform-strict activations: must compile. One ulp: they call libm (powf,
                // erff, erfcf, expf, logf) and eager may contract a multiply-add into an FMA.
                new ElementwiseCase("tanh", true, true, (sd, v) -> sd.math.tanh("out", v[0])),
                new ElementwiseCase("gelu", true, true, (sd, v) -> sd.nn.gelu("out", v[0])),
                new ElementwiseCase("precise_gelu", true, true, (sd, v) -> sd.nn.preciseGelu("out", v[0])),
                new ElementwiseCase("erf", true, true, (sd, v) -> sd.math.erf("out", v[0])),
                new ElementwiseCase("erfc", true, true, (sd, v) -> sd.math.erfc("out", v[0])),
                new ElementwiseCase("mish", true, true,
                        (sd, v) -> sd.updateVariableNameAndReference(new Mish(sd, v[0], false).outputVariable(), "out")),
                new ElementwiseCase("selu", true, true, (sd, v) -> sd.nn.selu("out", v[0])),
                new ElementwiseCase("hard_sigmoid", true, true, (sd, v) -> sd.nn.hardSigmoid("out", v[0])));
    }

    private static SameDiff graph(ElementwiseCase c) {
        SameDiff sd = SameDiff.create();
        SDVariable a = sd.placeHolder("a", DataType.FLOAT, SHAPE);
        SDVariable b = sd.placeHolder("b", DataType.FLOAT, SHAPE);
        // Multiplying by one keeps NaN, infinities and signed zeros: the op sees the raw inputs
        // while still sharing a segment with an element-wise producer.
        SDVariable[] produced = {a.mul("pa", 1.0), b.mul("pb", 1.0)};
        c.op.apply(sd, produced);
        sd.setOutputs("out");
        return sd;
    }

    private static Map<String, INDArray> inputs() {
        return Map.of("a", Nd4j.createFromArray(A).reshape(SHAPE), "b", Nd4j.createFromArray(B).reshape(SHAPE));
    }

    // The oracle for every case here is the native op definition the KernelSpec row describes
    // (sd_elu / simdOps::GELU / simdOps::LogSigmoid / ... in templatemath.h / ops.h), not whatever
    // a host vendor eltwise helper happens to compute. elu / gelu / logsigmoid (and others) have
    // oneDNN rows (libnd4j/include/ops/declarable/platform/mkldnn/onednnOps.cpp: eltwise_elu /
    // eltwise_swish / eltwise_soft_relu) that evaluate exp in the vendor's few-ulp form and are
    // admitted only inside a documented vendor-exact domain (onednnPrimitives.cpp
    // forwardDomainRejection), a call holding an element outside it being declined before the
    // vendor runs. That domain is a deliberate, documented vendor-ULP map of the op -- not the op
    // definition -- so a vendor result inside it can still be a couple of ULP away from the true
    // scalar formula the KernelSpec row/MLIR lane reproduce exactly. Disabling helpers for this
    // eager reference call routes every op through its native functor, matching what the row
    // describes.
    private static INDArray eager(ElementwiseCase c, Map<String, INDArray> in) {
        boolean enabled = InferenceSession.isDynamicShapePlanEnabled();
        InferenceSession.setDynamicShapePlanEnabled(false);
        Environment env = Nd4j.getEnvironment();
        boolean helpersWereAllowed = env.helpersAllowed();
        env.allowHelpers(false);
        try (SameDiff sd = graph(c)) {
            return sd.output(in, "out").get("out").dup();
        } finally {
            env.allowHelpers(helpersWereAllowed);
            InferenceSession.setDynamicShapePlanEnabled(enabled);
        }
    }

    private static void assertMatchesEager(ElementwiseCase c, INDArray expected, INDArray actual, String when) {
        assertArrayEquals(expected.shape(), actual.shape(), c.name + ": shape " + when);
        assertEquals(expected.dataType(), actual.dataType(), c.name + ": dtype " + when);
        float[] e = expected.dup('c').data().asFloat();
        float[] a = actual.dup('c').data().asFloat();
        if (!c.libm) {
            // Bitwise (NaN compared as NaN, -0.0 distinct from +0.0).
            assertArrayEquals(e, a, c.name + ": values " + when);
            return;
        }
        for (int i = 0; i < e.length; i++) {
            String msg = c.name + ": element " + i + " (a=" + A[i] + ") " + when
                    + " expected=" + e[i] + " actual=" + a[i];
            if (Float.isNaN(e[i]) || Float.isInfinite(e[i]) || e[i] == 0.0f) {
                assertEquals(Float.floatToIntBits(e[i]), Float.floatToIntBits(a[i]), msg);
            } else {
                assertTrue(Math.abs(e[i] - a[i]) <= Math.ulp(e[i]), msg);
            }
        }
    }

    @ParameterizedTest(name = "{0}")
    @MethodSource("cases")
    void compiledOrDeclinedElementwiseMatchesEager(ElementwiseCase c) {
        boolean enabled = InferenceSession.isDynamicShapePlanEnabled();
        Environment env = Nd4j.getEnvironment();
        boolean previousPrimitiveHelpers = env.helpersAllowed();
        // eager() already uses the native primitive. Warmup must use the same
        // contract, not a vendor approximation that can differ by several ULP.
        env.allowHelpers(false);
        InferenceSession.setDynamicShapePlanEnabled(true);
        try (SameDiff sd = graph(c)) {
            sd.setGraphExecutionMode(GraphExecutionMode.AUTO);
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);

            Map<String, INDArray> in = inputs();
            INDArray expected = eager(c, in);
            INDArray warm = sd.output(in, "out").get("out").dup();
            assertMatchesEager(c, expected, warm, "before backend override");

            DspHandle handle = sd.dsp();
            DspPlanCompilation.requireCompiled(handle, "warm-up before MLIR override");
            DspPlanCompilation.requireSegmentBackend(handle, MLIR_CPU);

            for (int i = 0; i < handle.numSegments(); i++) {
                BackendPlanManager.setSegmentBackendOverride(handle.getNativePlanHandle(), i, MLIR_CPU);
                handle.invalidateSegmentCache(i);
            }

            // The call that first recompiles under the override only warms up and compiles
            // the segment; it does not itself run the MLIR lane. Absorb that call here so
            // every iteration below (including iteration 0) is a genuine post-override run.
            DspPlanCompilation.executeUntilLaneExecuted(handle, () -> sd.output(in, "out").get("out"),
                    c.name + " settle after MLIR override");

            List<String> backends = new ArrayList<>();
            for (int iteration = 0; iteration < 2; iteration++) {
                INDArray actual = sd.output(in, "out").get("out");
                backends.clear();
                for (int i = 0; i < handle.numSegments(); i++) backends.add(i + "=" + handle.segmentCompiledBackend(i));
                // Compiled by MLIR CPU or declined to native: either way the values are eager's.
                assertMatchesEager(c, expected, actual, "at iteration " + iteration + ", segments " + backends
                        + ", a=" + Arrays.toString(A));
                if (c.requireCompiled) {
                    for (int i = 0; i < handle.numSegments(); i++) {
                        String compiled = handle.segmentCompiledBackend(i);
                        assertTrue(compiled != null && compiled.contains(MLIR_CPU),
                                c.name + ": segment " + i + " was not compiled by " + MLIR_CPU
                                        + " at iteration " + iteration + ", segments " + backends);
                    }
                }
            }
        } finally {
            env.allowHelpers(previousPrimitiveHelpers);
            InferenceSession.setDynamicShapePlanEnabled(enabled);
        }
    }
}
