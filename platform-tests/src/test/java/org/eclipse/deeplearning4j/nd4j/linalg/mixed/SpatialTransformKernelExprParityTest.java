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
package org.eclipse.deeplearning4j.nd4j.linalg.mixed;

import lombok.extern.slf4j.Slf4j;
import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.execution.DspDebugger;
import org.nd4j.common.tests.tags.TagNames;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.api.ops.impl.image.GridSample;
import org.nd4j.linalg.factory.Nd4j;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Parity for the SPATIAL_TRANSFORM family hooks (SpatialTransformStageHooks.h, ADR-0134): affine_grid and
 * grid_sample through a SameDiff/DSP-compiled plan, every {@link GridSample.Mode} and
 * {@link GridSample.PaddingMode}, both 2D (rank 4) and 3D (rank 5), FLOAT and HALF storage, each case
 * compared against the native op run eagerly (no SameDiff graph, so no DSP plan is ever built for it).
 * {@link #assertRanOnCompiledLane} proves every slot the op produced actually ran on a compiled lane
 * (wasCompiled, not isNativeHandled, per the plan's own compilation audit) rather than passing only because
 * every configuration silently fell back to native -- a graph this family's hooks decline to admit would
 * fail that assertion, not the value comparison.
 */
@Slf4j
@Tag(TagNames.FULL_CI)
@DisplayName("SPATIAL_TRANSFORM KernelExpr compiled-lane parity (affine_grid / grid_sample)")
public class SpatialTransformKernelExprParityTest {

    private final List<SameDiff> activeSds = new ArrayList<>();

    @AfterEach
    void cleanup() {
        for (SameDiff sd : activeSds) {
            try {
                sd.close();
            } catch (Exception e) {
                log.warn("Error closing SameDiff: {}", e.getMessage());
            }
        }
        activeSds.clear();
    }

    private SameDiff track(SameDiff sd) {
        activeSds.add(sd);
        return sd;
    }

    // ───────────────────────── deterministic input generation ─────────────────────────

    private static INDArray spatialValues(DataType type, long[] shape, double scale, double offset) {
        long length = Arrays.stream(shape).reduce(1, (a, b) -> a * b);
        double[] values = new double[(int) length];
        for (int i = 0; i < values.length; i++) values[i] = (((i * 37) % 101) / 100.0) * scale + offset;
        return Nd4j.createFromArray(values).reshape(shape).castTo(type);
    }

    /** theta [N, 2, 3]: a near-identity 2D affine map with a small rotation/shear and translation per batch. */
    private static INDArray affineTheta2D(long n, DataType type) {
        double[] values = new double[(int) (n * 6)];
        for (int b = 0; b < n; b++) {
            double t = 0.1 * (b + 1);
            double[] row = {0.9 + t, -0.2 * t, 0.05 * b, 0.15 * t, 1.1 - t, -0.05 * b};
            System.arraycopy(row, 0, values, b * 6, 6);
        }
        return Nd4j.createFromArray(values).reshape(n, 2, 3).castTo(type);
    }

    /** theta [N, 3, 4]: a near-identity 3D affine map, same construction as the 2D form above. */
    private static INDArray affineTheta3D(long n, DataType type) {
        double[] values = new double[(int) (n * 12)];
        for (int b = 0; b < n; b++) {
            double t = 0.1 * (b + 1);
            double[] row = {0.9 + t, -0.1 * t, 0.05 * b, 0.02 * b,
                    0.1 * t, 0.9 - t, -0.05 * b, 0.03 * b,
                    -0.05 * b, 0.05 * b, 0.95 + t, -0.02 * b};
            System.arraycopy(row, 0, values, b * 12, 12);
        }
        return Nd4j.createFromArray(values).reshape(n, 3, 4).castTo(type);
    }

    // ───────────────────────── native reference (eager, no SameDiff graph) ─────────────────────────

    private static INDArray nativeAffineGrid(INDArray theta, int[] size, int alignCorners) {
        DynamicCustomOp call = DynamicCustomOp.builder("affine_grid")
                .addInputs(theta, Nd4j.createFromArray(size))
                .addIntegerArguments(alignCorners)
                .build();
        return Nd4j.exec(call)[0].dup();
    }

    private static INDArray nativeGridSample(INDArray input, INDArray grid, int mode, int paddingMode,
                                              int alignCorners) {
        DynamicCustomOp call = DynamicCustomOp.builder("grid_sample")
                .addInputs(input, grid)
                .addIntegerArguments(mode, paddingMode, alignCorners)
                .build();
        return Nd4j.exec(call)[0].dup();
    }

    // ───────────────────────── compiled lane (SameDiff graph through the DSP plan) ─────────────────────────

    /** theta is a placeholder (fed below) so this graph goes through the normal placeholder-driven DSP
     *  compile path rather than any constant-folding shortcut; size stays a constant since affine_grid's
     *  own shape function reads its values at shape-inference time. */
    private INDArray compiledAffineGrid(INDArray theta, int[] size, int alignCorners) {
        SameDiff sd = track(SameDiff.create());
        SDVariable thetaVar = sd.placeHolder("theta", theta.dataType(), theta.shape());
        SDVariable sizeVar = sd.constant("size", Nd4j.createFromArray(size));
        SDVariable gridVar = sd.image().affineGrid(thetaVar, sizeVar, alignCorners != 0);
        // ADR-0142 requires at least 2 ops for a host lane in AUTO mode; affine_grid's DOUBLE coordinate
        // scope declines OpenVINO/oneDNN Graph on CPU and compiles on Triton CPU once paired in a 2-op range.
        long[] outShape = size.length == 4
                ? new long[]{size[0], size[2], size[3], 2}
                : new long[]{size[0], size[2], size[3], size[4], 3};
        SDVariable zeroVar = sd.placeHolder("zero", theta.dataType(), outShape);
        SDVariable outVar = gridVar.add("out", zeroVar);
        Map<String, INDArray> feeds = new HashMap<>();
        feeds.put("theta", theta);
        feeds.put("zero", Nd4j.zeros(theta.dataType(), outShape));
        INDArray out = sd.output(feeds, outVar.name()).get(outVar.name()).dup();
        assertRanOnCompiledLane(sd, "affine_grid");
        return out;
    }

    private INDArray compiledGridSample(INDArray input, INDArray grid, GridSample.Mode mode,
                                         GridSample.PaddingMode paddingMode, int alignCorners) {
        SameDiff sd = track(SameDiff.create());
        SDVariable inputVar = sd.placeHolder("input", input.dataType(), input.shape());
        SDVariable gridVar = sd.placeHolder("grid", grid.dataType(), grid.shape());
        SDVariable outVar = new GridSample(sd, inputVar, gridVar, mode, paddingMode, alignCorners != 0).outputVariable();
        Map<String, INDArray> feeds = new HashMap<>();
        feeds.put("input", input);
        feeds.put("grid", grid);
        INDArray out = sd.output(feeds, outVar.name()).get(outVar.name()).dup();
        assertRanOnCompiledLane(sd, "grid_sample");
        return out;
    }

    /** Every slot named {@code opName} in the compiled plan must report wasCompiled / not isNativeHandled
     *  in its own CompilationAuditEntry (DspDebugger#findOpLowering) -- the backend-agnostic proof that a
     *  compiled lane, not native, produced this op's output, without pinning a per-backend lane name. */
    private static void assertRanOnCompiledLane(SameDiff sd, String opName) {
        List<DspDebugger.OpLoweringInfo> lowerings = DspDebugger.attach(sd).findOpLowering(opName);
        assertFalse(lowerings.isEmpty(), "no '" + opName + "' slot found in the compiled plan");
        for (DspDebugger.OpLoweringInfo info : lowerings) {
            assertTrue(info.wasCompiled && !info.isNativeHandled,
                    "expected '" + opName + "' to run on a compiled lane: " + info);
        }
    }

    private static void assertWithinBound(String what, INDArray expected, INDArray actual, double relative,
                                           double absolute) {
        assertArrayEquals(expected.shape(), actual.shape(), what + ": shape mismatch");
        double[] e = expected.castTo(DataType.DOUBLE).data().asDouble();
        double[] a = actual.castTo(DataType.DOUBLE).data().asDouble();
        for (int i = 0; i < e.length; i++) {
            double bound = Math.max(relative * Math.abs(e[i]), absolute);
            assertTrue(Math.abs(e[i] - a[i]) <= bound,
                    what + " @ " + i + ": native=" + e[i] + " compiled=" + a[i] + " exceeds bound " + bound);
        }
    }

    // ───────────────────────── affine_grid ─────────────────────────

    /** affine_grid's shape function (affine_grid.cpp) and {@code AffineGrid.calculateOutputDataTypes} both follow
     *  theta's own dtype (PyTorch/ONNX contract), so a HALF theta produces a HALF grid and
     *  {@link org.nd4j.linalg.api.ops.impl.image.AffineGrid} admits it like any other matching-dtype pair --
     *  matching the row's own {@code KDT_FLOAT_TYPES} registration (KernelSpecOpTable.cpp), same as grid_sample. */
    static Stream<Arguments> affineGrid2DCases() {
        List<Arguments> out = new ArrayList<>();
        for (DataType type : new DataType[]{DataType.FLOAT, DataType.HALF})
            for (int alignCorners : new int[]{0, 1})
                out.add(Arguments.of(type, alignCorners));
        return out.stream();
    }

    @ParameterizedTest(name = "affine_grid 2D {0} alignCorners={1}: compiled lane matches native")
    @MethodSource("affineGrid2DCases")
    void affineGrid2DCompiledLaneMatchesNative(DataType type, int alignCorners) {
        int[] size = {2, 1, 4, 5};
        INDArray theta = affineTheta2D(size[0], type);
        String what = "affine_grid 2D " + type + " alignCorners=" + alignCorners;

        INDArray nativeOut = nativeAffineGrid(theta, size, alignCorners);
        INDArray compiledOut = compiledAffineGrid(theta, size, alignCorners);

        boolean half = type == DataType.HALF;
        assertWithinBound(what, nativeOut, compiledOut, half ? 2e-2 : 1e-4, half ? 2e-2 : 1e-5);
    }

    /** Same theta-follows-dtype reasoning as {@link #affineGrid2DCases}. */
    static Stream<Arguments> affineGrid3DCases() {
        List<Arguments> out = new ArrayList<>();
        for (DataType type : new DataType[]{DataType.FLOAT, DataType.HALF})
            for (int alignCorners : new int[]{0, 1})
                out.add(Arguments.of(type, alignCorners));
        return out.stream();
    }

    @ParameterizedTest(name = "affine_grid 3D {0} alignCorners={1}: compiled lane matches native")
    @MethodSource("affineGrid3DCases")
    void affineGrid3DCompiledLaneMatchesNative(DataType type, int alignCorners) {
        int[] size = {2, 1, 3, 4, 4};  // N, C, D, H, W
        INDArray theta = affineTheta3D(size[0], type);
        String what = "affine_grid 3D " + type + " alignCorners=" + alignCorners;

        INDArray nativeOut = nativeAffineGrid(theta, size, alignCorners);
        INDArray compiledOut = compiledAffineGrid(theta, size, alignCorners);

        boolean half = type == DataType.HALF;
        assertWithinBound(what, nativeOut, compiledOut, half ? 2e-2 : 1e-4, half ? 2e-2 : 1e-5);
    }

    // ───────────────────────── grid_sample ─────────────────────────

    static Stream<Arguments> gridSample2DCases() {
        List<Arguments> out = new ArrayList<>();
        for (DataType type : new DataType[]{DataType.FLOAT, DataType.HALF})
            for (GridSample.Mode mode : GridSample.Mode.values())
                for (GridSample.PaddingMode paddingMode : GridSample.PaddingMode.values())
                    for (int alignCorners : new int[]{0, 1})
                        out.add(Arguments.of(type, mode, paddingMode, alignCorners));
        return out.stream();
    }

    @ParameterizedTest(name = "grid_sample 2D {0} mode={1} paddingMode={2} alignCorners={3}: compiled lane matches native")
    @MethodSource("gridSample2DCases")
    void gridSample2DCompiledLaneMatchesNative(DataType type, GridSample.Mode mode,
                                                GridSample.PaddingMode paddingMode, int alignCorners) {
        long[] inputShape = {2, 3, 4, 5};
        long[] gridShape = {2, 4, 4, 2};
        INDArray input = spatialValues(type, inputShape, 4.0, -2.0);
        INDArray grid = spatialValues(type, gridShape, 2.4, -1.2);
        String what = "grid_sample 2D " + type + " mode=" + mode + " paddingMode=" + paddingMode
                + " alignCorners=" + alignCorners;

        INDArray nativeOut = nativeGridSample(input, grid, mode.ordinal(), paddingMode.ordinal(), alignCorners);
        INDArray compiledOut = compiledGridSample(input, grid, mode, paddingMode, alignCorners);

        boolean half = type == DataType.HALF;
        assertWithinBound(what, nativeOut, compiledOut, half ? 3e-2 : 1e-4, half ? 3e-2 : 1e-5);
    }

    /** mode == BICUBIC at rank 3 takes grid_sample's own trilinear fallback (no 3D bicubic form exists,
     *  natively or in the compiled graph) -- included anyway so both sides' agreement on that fallback is
     *  itself checked, not assumed. */
    static Stream<Arguments> gridSample3DCases() {
        List<Arguments> out = new ArrayList<>();
        for (DataType type : new DataType[]{DataType.FLOAT, DataType.HALF})
            for (GridSample.Mode mode : GridSample.Mode.values())
                for (GridSample.PaddingMode paddingMode : GridSample.PaddingMode.values())
                    for (int alignCorners : new int[]{0, 1})
                        out.add(Arguments.of(type, mode, paddingMode, alignCorners));
        return out.stream();
    }

    @ParameterizedTest(name = "grid_sample 3D {0} mode={1} paddingMode={2} alignCorners={3}: compiled lane matches native")
    @MethodSource("gridSample3DCases")
    void gridSample3DCompiledLaneMatchesNative(DataType type, GridSample.Mode mode,
                                                GridSample.PaddingMode paddingMode, int alignCorners) {
        long[] inputShape = {1, 2, 3, 4, 4};
        long[] gridShape = {1, 3, 3, 3, 3};
        INDArray input = spatialValues(type, inputShape, 4.0, -2.0);
        INDArray grid = spatialValues(type, gridShape, 2.4, -1.2);
        String what = "grid_sample 3D " + type + " mode=" + mode + " paddingMode=" + paddingMode
                + " alignCorners=" + alignCorners;

        INDArray nativeOut = nativeGridSample(input, grid, mode.ordinal(), paddingMode.ordinal(), alignCorners);
        INDArray compiledOut = compiledGridSample(input, grid, mode, paddingMode, alignCorners);

        boolean half = type == DataType.HALF;
        assertWithinBound(what, nativeOut, compiledOut, half ? 3e-2 : 1e-4, half ? 3e-2 : 1e-5);
    }
}
