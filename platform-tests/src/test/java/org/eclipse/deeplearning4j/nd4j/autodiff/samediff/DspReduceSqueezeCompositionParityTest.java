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

import lombok.extern.slf4j.Slf4j;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.execution.GraphExecutionMode;
import org.nd4j.autodiff.samediff.internal.InferenceSession;
import org.nd4j.common.config.ND4JSystemProperties;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.ops.transforms.Transforms;

import java.util.Arrays;
import java.util.Collections;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * {@code reduce_sum}/{@code reduce_mean}/{@code reduce_prod} with {@code keepDims=false}: a vendor
 * reduction primitive needs the reduced axes present at size 1 in its destination descriptor
 * (oneDNN's {@code dnnl::reduction} requires dst ndims == src ndims), while a real
 * {@code keepDims=false} call's result has those axes squeezed out. oneDNN's reduction primitive
 * ({@code OneDnnReductionPrimitive}, onednnPrimitives.cpp) reconciles the two by describing the
 * keepDims=true layout over the caller's own buffer (same buffer, same element count, never a
 * copy) and runs one reduction call; a primitive that cannot give the reduction that
 * destination declines before its call and the native op runs (ADR-0184). This test only asserts
 * the OUTCOME (every backend's DSP-compiled AUTO plan matches the analytic reduction, and the
 * helper-enabled result equals the helper-free native result) rather than pinning to one engine.
 *
 * <p>Covers both a single reduced axis and multiple reduced axes for all three ops, since the
 * squeezed result geometry depends on the full axis list, not just one axis.
 *
 * <p><b>Run:</b>
 * <pre>
 *   cd platform-tests &amp;&amp; mvn test \
 *       -Dtest=DspReduceSqueezeCompositionParityTest \
 *       -Dbackend.artifactId=nd4j-native \
 *       2&gt;&amp;1 | tee /tmp/dsp-reduce-squeeze-composition-parity.log
 * </pre>
 */
@Slf4j
@Tag("dsp")
@DisplayName("reduce_sum/reduce_mean/reduce_prod keepDims=false matches the analytic reduction inside a DSP AUTO plan")
public class DspReduceSqueezeCompositionParityTest {

    private static final long[] SHAPE = {5, 6, 7};

    private enum ReduceKind { SUM, MEAN, PROD }

    static Stream<Arguments> cases() {
        return Stream.of(
                Arguments.of(ReduceKind.SUM, new long[] {1}),
                Arguments.of(ReduceKind.SUM, new long[] {0, 2}),
                // Every axis reduced: DerivedDelegationHelper.cpp's registration loop now probes
                // the single-call sample end-to-end before it wins the row's slot (the keepDims
                // mismatch is shape-independent, but this is the shape class distillation_kl_loss's
                // ALL_AXES fix also produces -- a true scalar, rank 0 -- so it is covered here too).
                Arguments.of(ReduceKind.SUM, new long[] {0, 1, 2}),
                Arguments.of(ReduceKind.MEAN, new long[] {1}),
                Arguments.of(ReduceKind.MEAN, new long[] {0, 2}),
                Arguments.of(ReduceKind.MEAN, new long[] {0, 1, 2}),
                Arguments.of(ReduceKind.PROD, new long[] {1}),
                Arguments.of(ReduceKind.PROD, new long[] {0, 2}),
                Arguments.of(ReduceKind.PROD, new long[] {0, 1, 2}));
    }

    @ParameterizedTest(name = "{0}_axes{1}")
    @MethodSource("cases")
    @DisplayName("keepDims=false reduction inside an AUTO plan matches the analytic reduction, 3 replays")
    public void testReduceSqueezeMatchesAnalytic(ReduceKind kind, long[] axes) {
        System.setProperty(ND4JSystemProperties.DYNAMIC_SHAPE_PLAN_ENABLED, "true");
        InferenceSession.setDynamicShapePlanEnabled(true);

        INDArray xData = randomFrom(SHAPE, 0x6a09e667);
        INDArray magnitude = magnitudeReference(kind, xData, axes);
        long reducedCount = reducedCount(axes);
        try {
            INDArray analytic = analyticReference(kind, xData, axes);
            try (SameDiff graph = SameDiff.create()) {
                graph.setGraphExecutionMode(GraphExecutionMode.AUTO);
                SDVariable x = graph.placeHolder("x", DataType.FLOAT, SHAPE);
                SDVariable out = reduce(kind, x, axes).rename("out");
                String label = kind + " axes=" + Arrays.toString(axes);
                for (int step = 0; step < 3; step++) {
                    INDArray actual = graph.output(Collections.singletonMap("x", xData), "out").get("out");
                    assertEquals(DataType.FLOAT, actual.dataType(), label + " dtype");
                    assertTrue(actual.rank() == SHAPE.length - axes.length,
                            label + " step=" + step + ": keepDims=false must squeeze the reduced axes, got shape "
                                    + Arrays.toString(actual.shape()));
                    assertWithinFloatReduction(analytic, actual, magnitude, reducedCount, 1,
                            label + " step=" + step + ": " + actual + " != analytic " + analytic);
                }
            } finally {
                analytic.close();
            }

            // Delegated (helpers allowed: a vendor reduction primitive serves the call or declines
            // it before its call) vs. native (helpers off, every vendor PlatformHelper
            // unregistered) must agree on the same graph.
            INDArray delegated;
            try (SameDiff graph = SameDiff.create()) {
                graph.setGraphExecutionMode(GraphExecutionMode.AUTO);
                SDVariable x = graph.placeHolder("x", DataType.FLOAT, SHAPE);
                SDVariable out = reduce(kind, x, axes).rename("out");
                delegated = graph.output(Collections.singletonMap("x", xData), "out").get("out").dup();
            }
            boolean helpersWereAllowed = Nd4j.getEnvironment().helpersAllowed();
            Nd4j.getEnvironment().allowHelpers(false);
            try (SameDiff graph = SameDiff.create()) {
                graph.setGraphExecutionMode(GraphExecutionMode.AUTO);
                SDVariable x = graph.placeHolder("x", DataType.FLOAT, SHAPE);
                SDVariable out = reduce(kind, x, axes).rename("out");
                INDArray native_ = graph.output(Collections.singletonMap("x", xData), "out").get("out");
                // Both sides are FLOAT folds, possibly in different orders: each is within one bound of the
                // exact value, so they are within two of each other.
                assertWithinFloatReduction(delegated, native_, magnitude, reducedCount, 2,
                        kind + " axes=" + Arrays.toString(axes) + ": delegated " + delegated + " != native " + native_);
            } finally {
                Nd4j.getEnvironment().allowHelpers(helpersWereAllowed);
                delegated.close();
            }
        } finally {
            magnitude.close();
            xData.close();
        }
    }

    /**
     * The output is FLOAT, so it can only be held to the rounding of a FLOAT reduction: a fold of n terms in
     * unit roundoff u = 2^-24 is within gamma_n = n*u / (1 - n*u) times the same reduction of |x| of the exact
     * value (the standard forward-error bound for recursive and pairwise sums and products alike), plus the
     * 1e-4 absolute floor. An absolute 1e-4 alone cannot hold: reduce_prod over all 210 elements here is
     * ~1.8e8, where adjacent floats are 16 apart.
     */
    private static void assertWithinFloatReduction(INDArray expected, INDArray actual, INDArray magnitude,
                                                   long reducedCount, int folds, String message) {
        double nu = reducedCount * Math.pow(2, -24);
        double gamma = nu / (1 - nu);
        INDArray difference = Transforms.abs(expected.castTo(DataType.DOUBLE).sub(actual.castTo(DataType.DOUBLE)), false);
        INDArray bound = magnitude.mul(folds * gamma).addi(1e-4);
        assertFalse(difference.gt(bound).any(), message + " (|difference| " + difference + " exceeds the FLOAT "
                + "reduction bound " + bound + ")");
    }

    /** The same reduction of |x|, in DOUBLE: the magnitude the FLOAT rounding bound scales with. */
    private static INDArray magnitudeReference(ReduceKind kind, INDArray x, long[] axes) {
        INDArray absolute = Transforms.abs(x.castTo(DataType.DOUBLE), false);
        try {
            return analyticReference(kind, absolute, axes);
        } finally {
            absolute.close();
        }
    }

    private static long reducedCount(long[] axes) {
        long count = 1;
        for (long axis : axes) count *= SHAPE[(int) axis];
        return count;
    }

    private static SDVariable reduce(ReduceKind kind, SDVariable x, long[] axes) {
        switch (kind) {
            case SUM:
                return x.sum(false, axes);
            case MEAN:
                return x.mean(false, axes);
            case PROD:
                return x.prod(false, axes);
            default:
                throw new IllegalStateException("unhandled " + kind);
        }
    }

    /** The same reduction computed directly from INDArray primitives, in DOUBLE, never through DSP. */
    private static INDArray analyticReference(ReduceKind kind, INDArray x, long[] axes) {
        INDArray xd = x.castTo(DataType.DOUBLE);
        switch (kind) {
            case SUM:
                return xd.sum(false, axes);
            case MEAN:
                return xd.mean(false, axes);
            case PROD:
                return xd.prod(false, axes);
            default:
                throw new IllegalStateException("unhandled " + kind);
        }
    }

    private static INDArray randomFrom(long[] shape, int seed) {
        long length = 1;
        for (long d : shape) length *= d;
        float[] values = new float[(int) length];
        int state = seed;
        for (int i = 0; i < values.length; i++) {
            state = state * 1664525 + 1013904223;
            // kept away from 0 (reduce_prod's identity is 1.0, and a 0 factor would make every
            // multi-element product zero regardless of whether the reduction's math is right).
            values[i] = (((state >>> 8) & 0xffff) / 65536.0f - 0.5f) * 0.2f + (((state >>> 16) & 1) == 0 ? 1.1f : -1.1f);
        }
        return Nd4j.createFromArray(values).reshape(shape).castTo(DataType.FLOAT);
    }
}
