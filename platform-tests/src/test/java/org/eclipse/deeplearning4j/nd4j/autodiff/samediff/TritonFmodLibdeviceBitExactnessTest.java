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
package org.eclipse.deeplearning4j.nd4j.autodiff.samediff;

import java.util.Map;
import java.util.stream.Stream;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.execution.DspHandle;
import org.nd4j.autodiff.samediff.execution.GraphExecutionMode;
import org.nd4j.autodiff.samediff.internal.InferenceSession;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.impl.transforms.pairwise.arithmetic.FModOp;
import org.nd4j.linalg.factory.Nd4j;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * ExprOp::FMOD on the Triton lane is not Vulkan's integer-significand
 * {@code composeFmodExact} (KernelExprIeeeMlir.h, a scalar MLIR builder for the Vulkan
 * lane's per-invocation values). Instead {@code kexprLibdevice} (TritonKernelExprLane.cpp) calls out to
 * CUDA's libdevice {@code __nv_fmodf}/{@code __nv_fmod} (KernelExprMath.cpp's
 * {@code put(ExprOp::FMOD, {"fmodf", "fmod", 2})}) through an opaque
 * {@code tt.extern_elementwise} call.
 *
 * <p>NVIDIA documents {@code __nv_fmodf}/{@code __nv_fmod} as exactly-rounded, IEEE-754
 * compliant implementations of C's {@code fmodf}/{@code fmod} (unlike the ULP-bounded
 * transcendental libdevice entries) -- the same contract the JVM's own
 * {@code Math.IEEEremainder}-adjacent {@code %} operator and native CPU {@code fmod}
 * honor. This test does not take that on faith: it drives FMOD through the Triton lane
 * (oracle = the same op executed eagerly, which on this backend runs the native CUDA
 * kernel, never Triton) across exactly the edge set where a non-bit-exact libm
 * implementation would first diverge -- subnormal operands (both as dividend and as a
 * subnormal pair), signed zero (sign-of-dividend preservation), and the two IEEE FMOD
 * special cases ({@code fmod(x, +-Inf) == x} for finite x; {@code fmod(+-Inf, y)} and
 * any NaN operand both produce NaN) -- for both FLOAT32 and DOUBLE (libdevice's f32/f64
 * split uses two different symbols, so each width is its own bit-exactness claim).
 *
 * <p>Native CUDA eager fmodf/fmod is the same libdevice function, so the two are expected to
 * agree. If this test is ever red, Triton's FMOD moves off {@code kexprLibdevice} onto a shared
 * exact composition (the descending shift-subtract sweep over BOUNDED_LOOP) instead of the
 * libdevice call.
 *
 * <p>Columns also cover a large quotient (exact for an IEEE fmod, wrong for any
 * {@code x - y * trunc(x / y)} shortcut), a subnormal divisor under a normal dividend, and an
 * exact negative multiple whose result must be -0. DOUBLE inputs are built from doubles, so the
 * DOUBLE subnormal columns really are binary64 subnormals.
 */
@Tag("dsp")
class TritonFmodLibdeviceBitExactnessTest {

    private static final long[] SHAPE = {1, 12};
    private static final int ITERATIONS = 2;

    static final class FmodCase {
        final String name;
        final DataType dtype;
        final double[] x;
        final double[] y;

        FmodCase(String name, DataType dtype, double[] x, double[] y) {
            this.name = name;
            this.dtype = dtype;
            this.x = x;
            this.y = y;
        }

        @Override
        public String toString() {
            return name;
        }
    }

    // Column layout, shared across FLOAT/DOUBLE cases: [normal, subnormal-dividend,
    // subnormal-pair, +0-dividend, -0-dividend, +Inf-divisor, -Inf-divisor, +Inf-dividend,
    // NaN-operand, large-quotient, subnormal-divisor-under-normal-dividend, exact negative
    // multiple (-0 result)].
    private static FmodCase floatCase() {
        float sub = Float.MIN_VALUE;        // smallest positive subnormal
        return new FmodCase("float32", DataType.FLOAT,
                new double[]{5.5, 3.0 * sub, 3.0 * sub, 0.0, -0.0, 7.25, -7.25, Float.POSITIVE_INFINITY, Float.NaN,
                        (double) 3.0e30f, 1.0, -4.0},
                new double[]{2.0, 7.0, 2.0 * sub, 3.0, 3.0, Float.POSITIVE_INFINITY, Float.NEGATIVE_INFINITY, 4.0, 1.0,
                        7.0, 3.0 * sub, 2.0});
    }

    private static FmodCase doubleCase() {
        double sub = Double.MIN_VALUE;      // smallest positive subnormal
        return new FmodCase("float64", DataType.DOUBLE,
                new double[]{5.5, 3.0 * sub, 3.0 * sub, 0.0, -0.0, 7.25, -7.25, Double.POSITIVE_INFINITY, Double.NaN,
                        1.0e300, 1.0, -4.0},
                new double[]{2.0, 7.0, 2.0 * sub, 3.0, 3.0, Double.POSITIVE_INFINITY, Double.NEGATIVE_INFINITY, 4.0, 1.0,
                        7.0, 3.0 * sub, 2.0});
    }

    static Stream<FmodCase> cases() {
        return Stream.of(floatCase(), doubleCase());
    }

    private static boolean isTritonAvailable() {
        try {
            return Nd4j.getNativeOps().isTritonAvailable();
        } catch (Throwable t) {
            return false;
        }
    }

    private static INDArray toArray(double[] values, DataType dtype) {
        if (dtype == DataType.DOUBLE) return Nd4j.createFromArray(values.clone()).reshape(SHAPE);
        float[] asFloat = new float[values.length];
        for (int i = 0; i < values.length; i++) asFloat[i] = (float) values[i];
        INDArray arr = Nd4j.createFromArray(asFloat).reshape(SHAPE);
        return dtype == DataType.FLOAT ? arr : arr.castTo(dtype);
    }

    private static void assertSameBits(double[] expected, double[] actual, String message) {
        assertEquals(expected.length, actual.length, message + ": length");
        for (int i = 0; i < expected.length; i++) {
            if (Double.isNaN(expected[i])) {
                assertTrue(Double.isNaN(actual[i]), message + ": element " + i + " expected NaN, got " + actual[i]);
            } else {
                assertEquals(Double.doubleToRawLongBits(expected[i]), Double.doubleToRawLongBits(actual[i]),
                        message + ": element " + i + " expected " + expected[i] + " (bits "
                                + Long.toHexString(Double.doubleToRawLongBits(expected[i])) + "), got " + actual[i]
                                + " (bits " + Long.toHexString(Double.doubleToRawLongBits(actual[i])) + ")");
            }
        }
    }

    @ParameterizedTest(name = "{0}")
    @MethodSource("cases")
    void fmodThroughTritonLibdeviceMatchesNativeBitForBit(FmodCase c) {
        assumeTrue(isTritonAvailable(), "CUDA backend with Triton JIT unavailable on this build");

        final boolean previousAll = Nd4j.getEnvironment().tritonCompileAll();
        final boolean dspEnabled = InferenceSession.isDynamicShapePlanEnabled();
        InferenceSession.setDynamicShapePlanEnabled(true);
        try (SameDiff graph = SameDiff.create()) {
            Nd4j.getEnvironment().setTritonCompileAll(true);

            SDVariable x = graph.placeHolder("x", c.dtype, SHAPE);
            SDVariable y = graph.placeHolder("y", c.dtype, SHAPE);
            // Two negations on each side: an elementwise producer fused with FMOD,
            // bit-preserving, so the FMOD segment itself is what Triton must compile.
            SDVariable px = graph.math().neg("negx1", graph.math().neg("negx0", x));
            SDVariable py = graph.math().neg("negy1", graph.math().neg("negy0", y));
            SDVariable out = new FModOp(graph, px, py).outputVariable();
            graph.setOutputs(out.name());
            graph.setGraphExecutionMode(GraphExecutionMode.TRITON);

            try (INDArray xIn = toArray(c.x, c.dtype);
                 INDArray yIn = toArray(c.y, c.dtype);
                 INDArray eager = Nd4j.exec(new FModOp(xIn, yIn, xIn.ulike()))) {
                double[] eagerValues = eager.castTo(DataType.DOUBLE).data().asDouble();
                Map<String, INDArray> feeds = Map.of("x", xIn, "y", yIn);

                INDArray actual = DspPlanCompilation.executeUntilLaneExecuted(
                        graph.dsp(),
                        () -> graph.output(feeds, out.name()).get(out.name()).dup(),
                        c.name + " Triton FMOD");
                try {
                    assertArrayEquals(SHAPE, actual.shape(), c.name + ": shape");
                    assertEquals(c.dtype, actual.dataType(), c.name + ": dtype");
                    assertSameBits(eagerValues, actual.castTo(DataType.DOUBLE).data().asDouble(),
                            c.name + ": Triton libdevice FMOD diverged from native FMOD"
                                    + " -- move Triton's FMOD off kexprLibdevice onto a shared exact composition");
                } finally {
                    actual.close();
                }

                // Run one extra steady-state call on the settled Triton plan and verify bit-exactness again.
                INDArray steady = graph.output(feeds, out.name()).get(out.name());
                assertArrayEquals(SHAPE, steady.shape(), c.name + ": steady shape");
                assertEquals(c.dtype, steady.dataType(), c.name + ": steady dtype");
                assertSameBits(eagerValues, steady.castTo(DataType.DOUBLE).data().asDouble(),
                        c.name + ": Triton libdevice FMOD diverged from native FMOD on steady-state replay");
            }

            DspHandle handle = graph.dsp();
            boolean compiledByTriton = false;
            StringBuilder backends = new StringBuilder();
            for (int i = 0; i < handle.numSegments(); i++) {
                String backend = handle.segmentCompiledBackend(i);
                backends.append(i).append('=').append(backend).append("; ");
                if (backend != null && backend.contains("Triton")) compiledByTriton = true;
            }
            assertTrue(compiledByTriton, c.name + ": the FMOD segment must be compiled by Triton (via its "
                    + "libdevice extern call), not silently fall back. Segments: " + backends);
        } finally {
            Nd4j.getEnvironment().setTritonCompileAll(previousAll);
            InferenceSession.setDynamicShapePlanEnabled(dspEnabled);
        }
    }
}
