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
package org.eclipse.deeplearning4j.nd4j.backends;

import lombok.extern.slf4j.Slf4j;
import org.apache.commons.math3.special.Gamma;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.parallel.Isolated;
import org.nd4j.common.config.ND4JSystemProperties;
import org.nd4j.common.tests.tags.TagNames;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.custom.Igamma;
import org.nd4j.linalg.api.ops.custom.Igammac;
import org.nd4j.linalg.api.ops.executioner.OpExecutioner;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.nativeblas.NativeOps;
import org.nd4j.nativeblas.NativeOpsHolder;
import org.nd4j.nativeblas.VulkanNativeOps;

import java.util.ArrayList;
import java.util.List;
import java.util.Random;
import java.util.function.IntConsumer;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assertions.fail;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * igamma and igammac, P(a, x) and Q(a, x), on Vulkan devices without shaderFloat64, where the recorder computes them
 * in binary32 (emitIgammaScaleF32 in VulkanOpLowerings.cpp). The scale x^a e^-x / Gamma(a) takes log Gamma(1 + a) from
 * its Taylor series below a = 0.2 and from Stirling's series at a + 4 up to a = 4, and from a = 4 on folds log(x / a)
 * into one Stirling expression. The other backends, and Vulkan devices with shaderFloat64, compute in double;
 * IncompleteGammaTest holds those to 4e-7.
 *
 * <p>No binary32 evaluation does better than the conditioning of log(scale), a sum of terms as large as a |log x|,
 * x and |log a| (|x - a| and a |log(x / a)| from a = 4), each rounded at FLOAT_EPSILON. The bound is
 * {@value #BOUND} FLOAT_EPSILON times that conditioning, relative, plus 8 ulps of 1 where the device forms the result
 * as one minus the other function (P for x > 1 and x > a, Q for x < 1 or x < a), plus the smallest normal. A float
 * emulation of the lowering stays within 4.8 of those units on IncompleteGammaTest's grid and seven random ones; the
 * Lanczos f32 scale it replaced reached 16 on that grid and 1800 on a random one.</p>
 *
 * <p>Devices with shaderFloat64 compute in f64 and are skipped. Run with
 * {@code -Dnd4j.environment.vulkanDisableShaderFloat64=true} to mask the feature (VulkanDeviceContext clears it before
 * the logical device is created) and test the f32 path on them.</p>
 */
@Slf4j
@Tag(TagNames.VULKAN)
@Isolated("Changes the native thread device")
@DisplayName("Vulkan binary32 incomplete gamma on devices without shaderFloat64")
public class VulkanIncompleteGammaF32Test {

    private static final double[] SHAPES = {1e-7, 5e-4, 0.01, 0.5, 1.0, 2.5, 10.0, 47.5, 300.0, 1000.0};
    /** SHAPES without 1e-7, which is subnormal in HALF. */
    private static final double[] HALF_SHAPES = {5e-4, 0.01, 0.5, 1.0, 2.5, 10.0, 47.5, 300.0, 1000.0};
    private static final double[] POINTS = {1e-3, 0.5, 1.0, 2.0, 9.9, 10.0, 30.0, 60.0, 100.0, 450.0, 1100.0, 5000.0};
    /** Log-uniform grids: shapes from 1e-7 to about 1600, points from 1e-3 to about 3200. */
    private static final long[] SEEDS = {11, 13, 17, 23, 29, 31};
    private static final int RANDOM_SHAPES = 40;
    private static final int RANDOM_POINTS = 30;
    private static final double BOUND = 10;
    private static final double FLOAT_EPSILON = Math.ulp(1.0f);
    private static final double COMPLEMENT_SLACK = 8 * Math.ulp(1.0f);

    private VulkanNativeOps ops;

    @BeforeEach
    void setUp() {
        assumeTrue(Nd4j.getExecutioner().type() == OpExecutioner.ExecutionerType.VULKAN, "Needs the Vulkan backend");
        ops = NativeOpsHolder.getInstance().getVulkanNativeOps();
        assumeTrue(ops.getAvailableDevices() >= 1, "Needs a Vulkan device");
    }

    @Test
    @DisplayName("FLOAT P and Q on IncompleteGammaTest's grid stay within the binary32 bound")
    void floatGrid() {
        forEachF32Device(device -> compare(device, DataType.FLOAT, SHAPES, POINTS, "grid"));
    }

    @Test
    @DisplayName("FLOAT P and Q on seeded log-uniform grids stay within the binary32 bound")
    void floatRandomGrids() {
        forEachF32Device(device -> {
            for (long seed : SEEDS) {
                Random random = new Random(seed);
                double[] shapes = logUniform(random, RANDOM_SHAPES, -7, 3.2);
                double[] points = logUniform(random, RANDOM_POINTS, -3, 3.5);
                compare(device, DataType.FLOAT, shapes, points, "seed " + seed);
            }
        });
    }

    @Test
    @DisplayName("HALF and BFLOAT16 compute in binary32 and round the result once")
    void sixteenBitRoundsTheF32ResultOnce() {
        forEachF32Device(device -> {
            compare(device, DataType.HALF, HALF_SHAPES, POINTS, "grid");
            compare(device, DataType.BFLOAT16, SHAPES, POINTS, "grid");
        });
    }

    @Test
    @DisplayName("FLOAT domain: NaN for a <= 0, x < 0 or NaN; P(a, 0) = 0, Q(a, 0) = 1, P(a, inf) = 1, Q(a, inf) = 0")
    void floatDomainEdges() {
        forEachF32Device(device -> {
            double[] a = {0.0, -1.0, 2.0, Double.NaN, 2.0, 3.0, 2.0};
            double[] x = {1.0, 1.0, -0.5, 1.0, Double.NaN, 0.0, Double.POSITIVE_INFINITY};
            INDArray shapes = Nd4j.createFromArray(a).castTo(DataType.FLOAT);
            INDArray points = Nd4j.createFromArray(x).castTo(DataType.FLOAT);
            double[] p = run(shapes, points, false, DataType.FLOAT);
            double[] q = run(shapes, points, true, DataType.FLOAT);
            for (int i = 0; i < 5; i++) {
                assertTrue(Double.isNaN(p[i]), "device " + device + " igamma(" + a[i] + ", " + x[i] + ") = " + p[i]);
                assertTrue(Double.isNaN(q[i]), "device " + device + " igammac(" + a[i] + ", " + x[i] + ") = " + q[i]);
            }
            assertEquals(0.0, p[5], 0.0, "device " + device + " igamma(3, 0)");
            assertEquals(1.0, q[5], 0.0, "device " + device + " igammac(3, 0)");
            assertEquals(1.0, p[6], 0.0, "device " + device + " igamma(2, inf)");
            assertEquals(0.0, q[6], 0.0, "device " + device + " igammac(2, inf)");
        });
    }

    /** Every (shape, point) pair in {@code type}, against Commons Math on the inputs as rounded to {@code type}. */
    private static void compare(int device, DataType type, double[] shapeGrid, double[] pointGrid, String grid) {
        int n = shapeGrid.length * pointGrid.length;
        double[] a = new double[n];
        double[] x = new double[n];
        for (int i = 0; i < shapeGrid.length; i++) {
            for (int j = 0; j < pointGrid.length; j++) {
                a[i * pointGrid.length + j] = shapeGrid[i];
                x[i * pointGrid.length + j] = pointGrid[j];
            }
        }
        INDArray shapes = Nd4j.createFromArray(a).castTo(type);
        INDArray points = Nd4j.createFromArray(x).castTo(type);
        double[] typedA = shapes.data().asDouble();
        double[] typedX = points.data().asDouble();
        double[] p = run(shapes, points, false, type);
        double[] q = run(shapes, points, true, type);
        List<String> failures = new ArrayList<>();
        double[] worst = {0.0};
        String[] worstAt = {"none"};
        for (int k = 0; k < n; k++) {
            double ak = typedA[k];
            double xk = typedX[k];
            String at = "(" + ak + ", " + xk + ") " + type + " device " + device + " " + grid;
            check(failures, worst, worstAt, "igamma" + at, ak, xk,
                    Gamma.regularizedGammaP(ak, xk, 1e-16, Integer.MAX_VALUE), p[k], xk > 1 && xk > ak, type);
            check(failures, worst, worstAt, "igammac" + at, ak, xk,
                    Gamma.regularizedGammaQ(ak, xk, 1e-16, Integer.MAX_VALUE), q[k], xk < 1 || xk < ak, type);
        }
        log.info("{} device {} {}: worst {} units at {}", type, device, grid, String.format("%.3f", worst[0]),
                worstAt[0]);
        assertTrue(failures.isEmpty(), () -> failures.size() + " of " + (2 * n) + " values outside the binary32 bound:\n"
                + String.join("\n", failures.subList(0, Math.min(25, failures.size()))));
    }

    private static void check(List<String> failures, double[] worst, String[] worstAt, String what, double a, double x,
                              double expected, double actual, boolean complemented, DataType type) {
        double relative = FLOAT_EPSILON * conditioning(a, x) * expected;
        double slack = (complemented ? COMPLEMENT_SLACK : 0) + storeRounding(type, expected) + Float.MIN_NORMAL;
        double error = Math.abs(actual - expected);
        double units = error > slack && relative > 0 ? (error - slack) / relative : 0.0;
        if (units > worst[0]) {
            worst[0] = units;
            worstAt[0] = what;
        }
        if (!(actual >= 0 && actual <= 1) || !(error <= BOUND * relative + slack)) {
            failures.add(what + ": expected " + expected + ", got " + actual + " (" + String.format("%.2f", units)
                    + " units" + (complemented ? ", complemented" : "") + ")");
        }
    }

    /** The size of the terms log(scale) sums, each rounded at FLOAT_EPSILON. */
    private static double conditioning(double a, double x) {
        if (a < 4) {
            return 1 + Math.abs(a * Math.log(x)) + x + Math.abs(Math.log(a));
        }
        return 1 + Math.abs(x - a) + a * Math.abs(Math.log(x / a));
    }

    /** One ulp of the 16-bit store that rounds the binary32 result; none for FLOAT. */
    private static double storeRounding(DataType type, double expected) {
        if (type == DataType.HALF) {
            return expected * Math.scalb(1.0, -10) + Math.scalb(1.0, -24);
        }
        if (type == DataType.BFLOAT16) {
            return expected * Math.scalb(1.0, -7);
        }
        return 0.0;
    }

    private static double[] run(INDArray shapes, INDArray points, boolean upper, DataType type) {
        INDArray out = Nd4j.exec(upper ? new Igammac(shapes, points) : new Igamma(shapes, points))[0];
        assertEquals(type, out.dataType());
        return out.data().asDouble();
    }

    private static double[] logUniform(Random random, int count, double lowExponent, double highExponent) {
        double[] values = new double[count];
        for (int i = 0; i < count; i++) {
            values[i] = Math.pow(10.0, lowExponent + (highExponent - lowExponent) * random.nextDouble());
        }
        return values;
    }

    /**
     * Runs {@code body} on every Vulkan device without shaderFloat64, then restores the thread's device. Skips when
     * every device has it.
     */
    private void forEachF32Device(IntConsumer body) {
        Integer previous = Nd4j.getAffinityManager().getDeviceForCurrentThread();
        int admitted = 0;
        try {
            for (int device = 0; device < ops.getAvailableDevices(); device++) {
                if (computesInF64(device)) {
                    continue;
                }
                useDevice(device);
                body.accept(device);
                admitted++;
            }
        } finally {
            if (previous != null) {
                useDevice(previous);
            }
        }
        assumeTrue(admitted > 0, "Every Vulkan device enables shaderFloat64, so igamma computes in f64; mask it with -D"
                + ND4JSystemProperties.ENV_VULKAN_DISABLE_SHADER_FLOAT64 + "=true to test the binary32 path");
    }

    /** The recorder's choice: f64 where the logical device enables shaderFloat64. A probe failure fails the test. */
    private boolean computesInF64(int device) {
        int enabled = ops.vulkanIsFp64Supported(device);
        if (enabled != 0 && enabled != 1) {
            fail("vulkanIsFp64Supported(" + device + ") probe failed (returned " + enabled + "): "
                    + ops.lastErrorMessage());
        }
        return enabled == 1;
    }

    private void useDevice(int device) {
        Nd4j.getAffinityManager().setDeviceForCurrentThread(device);
        assertEquals(1, ops.setDevice(device), () -> "setDevice(" + device + "): " + ops.lastErrorMessage());
    }
}
