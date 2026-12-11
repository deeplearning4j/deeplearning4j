/* ******************************************************************************
 * This program and the accompanying materials are made available under the
 * terms of the Apache License, Version 2.0 which is available at
 * https://www.apache.org/licenses/LICENSE-2.0.
 * SPDX-License-Identifier: Apache-2.0
 ******************************************************************************/
package org.eclipse.deeplearning4j.nd4j.backends;

import lombok.extern.slf4j.Slf4j;
import org.eclipse.deeplearning4j.nd4j.linalg.rng.CounterSamplingMirror;
import org.eclipse.deeplearning4j.nd4j.linalg.rng.CounterSamplingMirror.Sample;
import org.eclipse.deeplearning4j.nd4j.linalg.rng.PhiloxReference;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.parallel.Isolated;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.common.tests.tags.TagNames;
import org.nd4j.imports.NoOpNameFoundException;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.BaseTransformStrictOp;
import org.nd4j.linalg.api.ops.Op;
import org.nd4j.linalg.api.ops.executioner.OpExecutioner;
import org.nd4j.linalg.api.ops.impl.transforms.strict.ACos;
import org.nd4j.linalg.api.ops.impl.transforms.strict.ASin;
import org.nd4j.linalg.api.ops.impl.transforms.strict.ATan;
import org.nd4j.linalg.api.ops.impl.transforms.strict.Cos;
import org.nd4j.linalg.api.ops.impl.transforms.strict.Erf;
import org.nd4j.linalg.api.ops.impl.transforms.strict.Erfc;
import org.nd4j.linalg.api.ops.impl.transforms.strict.Exp;
import org.nd4j.linalg.api.ops.impl.transforms.strict.Expm1;
import org.nd4j.linalg.api.ops.impl.transforms.strict.Log;
import org.nd4j.linalg.api.ops.impl.transforms.strict.Log1p;
import org.nd4j.linalg.api.ops.impl.transforms.strict.Sin;
import org.nd4j.linalg.api.ops.impl.transforms.strict.Tan;
import org.nd4j.linalg.api.ops.random.BaseRandomOp;
import org.nd4j.linalg.api.ops.random.impl.BinomialDistribution;
import org.nd4j.linalg.api.ops.random.impl.BinomialDistributionEx;
import org.nd4j.linalg.api.ops.random.impl.GammaDistribution;
import org.nd4j.linalg.api.ops.random.impl.GaussianDistribution;
import org.nd4j.linalg.api.ops.random.impl.LogNormalDistribution;
import org.nd4j.linalg.api.ops.random.impl.PoissonDistribution;
import org.nd4j.linalg.api.ops.random.impl.TruncatedNormalDistribution;
import org.nd4j.linalg.api.ops.random.impl.UniformDistribution;
import org.nd4j.linalg.api.rng.Random;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.nativeblas.NativeOps;

import java.math.BigDecimal;
import java.math.MathContext;
import java.math.RoundingMode;
import java.util.ArrayList;
import java.util.List;
import java.util.function.BiFunction;
import java.util.function.DoubleUnaryOperator;
import java.util.function.Function;
import java.util.function.IntConsumer;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assertions.fail;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * Binary64 transcendentals on Vulkan. GLSL.std.450 defines sin, cos, atan, erf, cosh, exp, log, ... for 16/32-bit
 * floats only, so VulkanF64MathExpansionPass (VulkanF64Math.cpp) expands every f64 math op the Vulkan
 * lowerings emit into binary64 arithmetic: fdlibm sin/cos kernels behind Cody-Waite and Payne-Hanek argument
 * reduction, fdlibm atan and cosh, and fdlibm/musl erf/erfc. Without those expansions every DOUBLE kernel that uses
 * one of them fails to compile, which is how Nd4j.randn on DOUBLE failed (Box-Muller's cos).
 *
 * Each op runs on every Vulkan device that enables shaderFloat64 and shaderInt64 on its logical device (the
 * vulkanIsFp64Supported / vulkanIsInt64Supported probes; a probe failure fails the test) and is held to libm accuracy: StrictMath (fdlibm,
 * under 1 ulp) for sin, cos, tan, atan, asin, acos and cosh, and a 40+ digit BigDecimal series for erf and erfc.
 * The inputs sweep every binary64 exponent so the Payne-Hanek path is exercised at every word alignment of 2/pi,
 * plus the classic hard reduction case 6381956970095103 * 2^797 and IEEE specials (signed zeros, infinities, NaN).
 *
 * The FLOAT cases cover the binary32 ports the lowerings use instead of GLSL.std.450 (whose Atan is only held to
 * 4096 ulp, whose Sin/Cos are only held to 2^-11 absolute, whose Log is 3 ulp with no subnormal guarantee, and which
 * has no Erf): fdlibm atanf behind atan/asin/acos, fdlibm erff/erfcf, fdlibm sinf/cosf kernels behind an integer
 * Payne-Hanek reduction, musl logf, the binary32 exp behind sd_exp (GLSL Exp is only held to 3 + 2|x| ulp), and
 * fdlibm expm1f/log1pf (expm1/log1p DOUBLE use the binary64 fdlibm ports). The random cases pin the Vulkan generator to the CPU/CUDA streams: binomial's
 * per-trial count, the DOUBLE uniform, the truncated normal's redraw (no clamping onto the bounds), and the
 * counter-based Poisson/Gamma samplers (CounterSampling in random_ops.h).
 */
@Slf4j
@Tag(TagNames.VULKAN)
@Isolated("Changes the native thread device")
@DisplayName("Vulkan binary64 transcendental expansions")
public class VulkanF64MathExpansionTest {

    private NativeOps ops;

    @BeforeEach
    void setUp() {
        assumeTrue(Nd4j.getExecutioner().type() == OpExecutioner.ExecutionerType.VULKAN, "Needs the Vulkan backend");
        ops = Nd4j.getNativeOps();
        assumeTrue(ops.getAvailableDevices() >= 1, "Needs a Vulkan device");
    }

    // ── trig ────────────────────────────────────────────────────────────────

    @Test
    @DisplayName("sin/cos DOUBLE match fdlibm across every exponent (Cody-Waite and Payne-Hanek)")
    void sinCosMatchFdlibm() {
        double[] inputs = trigInputs();
        forEachFp64Device(device -> {
            List<String> failures = new ArrayList<>();
            check(failures, "sin", device, inputs, run(Sin::new, inputs), StrictMath::sin, 2);
            check(failures, "cos", device, inputs, run(Cos::new, inputs), StrictMath::cos, 2);
            report(failures);
        });
    }

    @Test
    @DisplayName("tan DOUBLE (sin/cos) matches fdlibm away from its poles")
    void tanMatchesFdlibm() {
        double[] inputs = {0.0, -0.0, 1e-300, -1e-12, 0.1, 0.5, -0.785, 1.0, -1.0, 1.4, 2.0, 3.0, -10.0, 100.0,
                12345.678, 1e6, -1e9, 1e15, 1e22, 1e100, 1e300,
                Double.NaN, Double.POSITIVE_INFINITY, Double.NEGATIVE_INFINITY};
        forEachFp64Device(device -> {
            List<String> failures = new ArrayList<>();
            check(failures, "tan", device, inputs, run(Tan::new, inputs), StrictMath::tan, 6);
            report(failures);
        });
    }

    @Test
    @DisplayName("atan DOUBLE matches fdlibm on every reduction interval")
    void atanMatchesFdlibm() {
        List<Double> values = new ArrayList<>();
        for (double v : new double[]{0.0, -0.0, 1e-300, 1e-20, 1e-9, 0.3, 0.4375, 0.437499999, 0.5, 0.6875, 0.9,
                1.0, 1.1875, 1.5, 2.0, 2.4375, 3.0, 10.0, 1e10, 1e20, 1e300, Double.MAX_VALUE,
                Double.POSITIVE_INFINITY}) {
            values.add(v);
            values.add(-v);
        }
        for (int k = -400; k <= 400; k++) {
            double v = Math.pow(2.0, k / 8.0) * 1.0123;
            values.add(v);
            values.add(-v);
        }
        values.add(Double.NaN);
        double[] inputs = toArray(values);
        forEachFp64Device(device -> {
            List<String> failures = new ArrayList<>();
            check(failures, "atan", device, inputs, run(ATan::new, inputs), StrictMath::atan, 2);
            report(failures);
        });
    }

    @Test
    @DisplayName("asin/acos DOUBLE (atan-based recipes) match fdlibm over all of [-1, 1] and outside it")
    void asinAcosMatchFdlibm() {
        List<Double> values = new ArrayList<>();
        for (int i = -1000; i <= 1000; i++) {
            values.add(i / 1000.0);
        }
        // Walk onto both endpoints: 1 - 2^-k down to the last double below 1, where 1 - x*x would cancel to
        // nothing and the asin/acos condition number grows without bound.
        for (int k = 1; k <= 53; k++) {
            double nearOne = 1.0 - Math.scalb(1.0, -k);
            values.add(nearOne);
            values.add(-nearOne);
        }
        values.add(-0.0);
        values.add(1e-300);
        values.add(-1e-300);
        values.add(-1e-12);
        values.add(Math.nextUp(1.0));
        values.add(-Math.nextUp(1.0));
        values.add(2.0);
        values.add(-2.0);
        values.add(Double.POSITIVE_INFINITY);
        values.add(Double.NEGATIVE_INFINITY);
        values.add(Double.NaN);
        double[] inputs = toArray(values);
        forEachFp64Device(device -> {
            List<String> failures = new ArrayList<>();
            check(failures, "asin", device, inputs, run(ASin::new, inputs), StrictMath::asin, 8);
            check(failures, "acos", device, inputs, run(ACos::new, inputs), StrictMath::acos, 8);
            report(failures);
        });
    }

    @Test
    @DisplayName("asin/acos/atan FLOAT stay within a few ulp over the full domain (no GLSL Atan)")
    void asinAcosAtanFloatFullDomain() {
        List<Float> unit = new ArrayList<>();
        for (int i = -1000; i <= 1000; i++) {
            unit.add(i / 1000.0f);
        }
        for (int k = 1; k <= 24; k++) {
            float nearOne = 1.0f - Math.scalb(1.0f, -k);
            unit.add(nearOne);
            unit.add(-nearOne);
        }
        for (float v : new float[]{-0.0f, 1e-30f, -1e-30f, 1e-6f, -3e-4f, Math.nextUp(1.0f), -Math.nextUp(1.0f), 2.0f,
                -2.0f, Float.POSITIVE_INFINITY, Float.NEGATIVE_INFINITY, Float.NaN}) {
            unit.add(v);
        }
        float[] unitInputs = toFloatArray(unit);

        List<Float> wide = new ArrayList<>();
        // Every fdlibm atanf interval edge (7/16, 11/16, 19/16, 39/16, 2^26) from both sides, plus every exponent.
        for (float v : new float[]{0.0f, 1e-30f, 1e-6f, 0.3f, 0.4375f, Math.nextDown(0.4375f), 0.5f, 0.6875f,
                Math.nextDown(0.6875f), 0.9f, 1.0f, 1.1875f, Math.nextDown(1.1875f), 1.5f, 2.0f, 2.4375f,
                Math.nextDown(2.4375f), 3.0f, 10.0f, 6.7108864e7f, 1e10f, 1e30f, Float.MAX_VALUE,
                Float.POSITIVE_INFINITY}) {
            wide.add(v);
            wide.add(-v);
        }
        for (int k = -200; k <= 200; k++) {
            float v = (float) (Math.pow(2.0, k / 8.0) * 1.0123);
            wide.add(v);
            wide.add(-v);
        }
        wide.add(Float.NaN);
        float[] wideInputs = toFloatArray(wide);

        forEachDevice(device -> {
            List<String> failures = new ArrayList<>();
            checkFloat(failures, "asin", device, unitInputs, runFloat(ASin::new, unitInputs), StrictMath::asin, 8);
            checkFloat(failures, "acos", device, unitInputs, runFloat(ACos::new, unitInputs), StrictMath::acos, 8);
            checkFloat(failures, "atan", device, wideInputs, runFloat(ATan::new, wideInputs), StrictMath::atan, 3);
            report(failures);
        });
    }

    @Test
    @DisplayName("sin/cos FLOAT (fdlibm kernels, integer Payne-Hanek) stay within a few ulp at every exponent")
    void sinCosFloatMatchFdlibm() {
        float[] inputs = trigFloatInputs();
        forEachDevice(device -> {
            List<String> failures = new ArrayList<>();
            checkFloat(failures, "sin", device, inputs, runFloat(Sin::new, inputs), StrictMath::sin, 4);
            checkFloat(failures, "cos", device, inputs, runFloat(Cos::new, inputs), StrictMath::cos, 4);
            report(failures);
        });
    }

    /**
     * log FLOAT through the musl logf port: subnormals (which GLSL Log need not honour and FTZ devices flush), every
     * exponent, the neighbourhood of 1, and the specials. Zero takes CPU/CUDA's p_log substitution log(1e-5f) (both
     * signs), a negative non-zero is NaN, +inf is +inf and NaN stays NaN.
     */
    @Test
    @DisplayName("log FLOAT (musl logf port) stays within a few ulp from subnormals to MAX_VALUE, specials like CPU")
    void logFloatMatchesLibm() {
        float[] inputs = logFloatInputs();
        DoubleUnaryOperator reference = x -> x == 0.0 ? StrictMath.log((float) 1e-5) : StrictMath.log(x);
        forEachDevice(device -> {
            List<String> failures = new ArrayList<>();
            checkFloat(failures, "log", device, inputs, runFloat(Log::new, inputs), reference, 3);
            report(failures);
        });
    }

    // ── exp / expm1 ─────────────────────────────────────────────────────────

    /**
     * exp/expm1 FLOAT. exp runs through the binary32 port every non-attention exp lowering uses instead of GLSL Exp
     * (whose bound is 3 + 2|x| ulp): Cody-Waite reduction, a degree-7 kernel and a subnormal scale built from integer
     * bits, behind sd_exp's [-88, 88] input clamp. CPU and CUDA return expf(clamp(x)), so +-inf give e^+-88, the band
     * [-88, ln 2^-126) has subnormal results (which a device that flushes denormal arithmetic must still return), and
     * NaN stays NaN. expm1 is sd_expm1 on every backend: a true expm1 (the fdlibm expm1f port on Vulkan) behind the
     * same clamp, held to 2 ulp of expm1 itself -- so tiny arguments (where exp(x) - 1 cancelled to 0 or lost every
     * digit below ulp(1)) must come back as x(1 + x/2), +-0 keeps its sign, and x <= -88 gives exactly -1.
     */
    @Test
    @DisplayName("exp/expm1 FLOAT (no GLSL Exp, no exp - 1) stay within 2 ulp: full range, tiny args, subnormals, specials")
    void expExpm1FloatMatchLibm() {
        float[] inputs = expFloatInputs();
        float[] expm1Inputs = expm1FloatInputs();
        forEachDevice(device -> {
            List<String> failures = new ArrayList<>();
            checkFloat(failures, "exp", device, inputs, runFloat(Exp::new, inputs),
                    VulkanF64MathExpansionTest::sdExpFloat, 2);
            checkFloat(failures, "expm1", device, expm1Inputs, runFloat(Expm1::new, expm1Inputs),
                    VulkanF64MathExpansionTest::sdExpm1, 2);
            report(failures);
        });
    }

    /**
     * log1p FLOAT through the fdlibm log1pf port (sd_log1p on every backend), not log(1 + x): tiny arguments at every
     * exponent (where 1 + x rounds to 1 and log(1 + x) returned 0), the walk onto -1 from above (the k < 0
     * reduction), both edges of the direct (k = 0) interval, every exponent up to MAX_VALUE, and the specials:
     * x == -1 takes sd_log's value log(1e-5f) (p_log's zero substitute), x < -1 and -inf are NaN, +inf is +inf, +-0 keep their sign and NaN stays NaN.
     */
    @Test
    @DisplayName("log1p FLOAT (no log(1 + x)) stays within 2 ulp: tiny args, near -1, -1, below -1, +inf, NaN")
    void log1pFloatMatchesLibm() {
        float[] inputs = log1pFloatInputs();
        forEachDevice(device -> {
            List<String> failures = new ArrayList<>();
            checkFloat(failures, "log1p", device, inputs, runFloat(Log1p::new, inputs),
                    VulkanF64MathExpansionTest::sdLog1pFloat, 2);
            report(failures);
        });
    }

    /**
     * expm1/log1p DOUBLE: the same fdlibm ports in binary64 (s_expm1.c / s_log1p.c on i64 bits, no math op for the
     * expansion pass to cover), held to 2 ulp of StrictMath, with sd_expm1's clamp and sd_log1p's pole value log(1e-5).
     */
    @Test
    @DisplayName("expm1/log1p DOUBLE (fdlibm ports) stay within 2 ulp of StrictMath: tiny args, clamp, pole, specials")
    void expm1Log1pDoubleMatchFdlibm() {
        double[] expm1Inputs = expm1DoubleInputs();
        double[] log1pInputs = log1pDoubleInputs();
        forEachFp64Device(device -> {
            List<String> failures = new ArrayList<>();
            check(failures, "expm1", device, expm1Inputs, run(Expm1::new, expm1Inputs),
                    VulkanF64MathExpansionTest::sdExpm1, 2);
            check(failures, "log1p", device, log1pInputs, run(Log1p::new, log1pInputs),
                    VulkanF64MathExpansionTest::sdLog1pDouble, 2);
            report(failures);
        });
    }

    /**
     * exp DOUBLE: fdlibm's e_exp.c Cody-Waite reduction and degree-13 Taylor kernel, shared with every other
     * backend's binary64 exp as KernelExprMath.cpp's composeExpCodyWaite -- this
     * file's expF64 composes into it instead of hand-porting the reduction a second time. Held to 2 ulp of
     * StrictMath across every k*ln2 lattice point (where the reduced r is near 0), the fdlibm overflow/underflow
     * boundary from both sides, and the specials.
     */
    private static double sdExpDouble(double x) {
        if (Double.isNaN(x)) {
            return Double.NaN;
        }
        return StrictMath.exp(Math.max(-88.0, Math.min(88.0, x)));
    }

    @Test
    @DisplayName("exp DOUBLE (shared Cody-Waite composition) matches sd_exp within 2 ulp: lattice points, clamp, specials")
    void expDoubleMatchesStrictMath() {
        double[] inputs = expDoubleInputs();
        forEachFp64Device(device -> {
            List<String> failures = new ArrayList<>();
            check(failures, "exp", device, inputs, run(Exp::new, inputs),
                    VulkanF64MathExpansionTest::sdExpDouble, 2);
            report(failures);
        });
    }

    // ── erf / erfc ──────────────────────────────────────────────────────────

    @Test
    @DisplayName("erf DOUBLE matches a high-precision reference on every interval")
    void erfMatchesReference() {
        List<Double> values = new ArrayList<>();
        for (double v : new double[]{0.0, 1e-300, 1e-20, 3e-9, 0.1, 0.25, 0.3, 0.5, 0.8, 0.84375, 0.84374999,
                0.9, 1.0, 1.2, 1.25, 1.5, 2.0, 2.857, 2.86, 3.5, 4.0, 5.0, 5.9, 6.0, 7.0, 30.0,
                Double.POSITIVE_INFINITY}) {
            values.add(v);
            values.add(-v);
        }
        for (double v = -6.5; v <= 6.5; v += 0.0731) {
            values.add(v);
        }
        values.add(Double.NaN);
        double[] inputs = toArray(values);
        forEachFp64Device(device -> {
            List<String> failures = new ArrayList<>();
            check(failures, "erf", device, inputs, run(Erf::new, inputs), x -> erfReference(x, false), 4);
            report(failures);
        });
    }

    @Test
    @DisplayName("erfc DOUBLE matches a high-precision reference through its far tail")
    void erfcMatchesReference() {
        List<Double> values = new ArrayList<>();
        for (double v : new double[]{0.0, 1e-300, 1e-20, 0.1, 0.2, 0.25, 0.3, 0.5, 0.8, 0.84375, 0.9, 1.0, 1.2,
                1.25, 1.5, 2.0, 2.857, 2.86, 3.5, 4.0, 6.0, 8.0, 10.0, 15.0, 20.0, 26.0, 28.0, 40.0,
                Double.POSITIVE_INFINITY}) {
            values.add(v);
            values.add(-v);
        }
        for (double v = -6.5; v <= 26.0; v += 0.137) {
            values.add(v);
        }
        values.add(Double.NaN);
        double[] inputs = toArray(values);
        forEachFp64Device(device -> {
            List<String> failures = new ArrayList<>();
            check(failures, "erfc", device, inputs, run(Erfc::new, inputs), x -> erfReference(x, true), 6);
            report(failures);
        });
    }

    @Test
    @DisplayName("erf/erfc FLOAT (binary32 fdlibm port) stay within a few ulp on every interval")
    void erfErfcFloatMatchReference() {
        List<Float> erfValues = new ArrayList<>();
        // fdlibm erff interval edges 2^-28, 0.84375, 1.25, 1/0.35, 6 and 28 from both sides.
        for (float v : new float[]{0.0f, 1e-30f, 3.7252903e-9f, 1e-6f, 0.1f, 0.25f, Math.nextDown(0.25f), 0.5f,
                0.8f, 0.84375f, Math.nextDown(0.84375f), 1.0f, 1.2f, 1.25f, Math.nextDown(1.25f), 2.0f,
                2.857142925262451f, Math.nextDown(2.857142925262451f), 3.5f, 4.0f, 5.9f, 6.0f, 7.0f, 30.0f,
                Float.POSITIVE_INFINITY}) {
            erfValues.add(v);
            erfValues.add(-v);
        }
        for (float v = -6.5f; v <= 6.5f; v += 0.0173f) {
            erfValues.add(v);
        }
        erfValues.add(Float.NaN);
        float[] erfInputs = toFloatArray(erfValues);

        List<Float> erfcValues = new ArrayList<>(erfValues);
        // erfc's far tail down to ~4e-37, still a normal binary32 (devices may flush subnormals).
        for (float v = 6.5f; v <= 9.0f; v += 0.0173f) {
            erfcValues.add(v);
        }
        erfcValues.add(9.0f);
        float[] erfcInputs = toFloatArray(erfcValues);

        forEachDevice(device -> {
            List<String> failures = new ArrayList<>();
            checkFloat(failures, "erf", device, erfInputs, runFloat(Erf::new, erfInputs),
                    x -> erfReference(x, false), 4);
            checkFloat(failures, "erfc", device, erfcInputs, runFloat(Erfc::new, erfcInputs),
                    x -> erfReference(x, true), 6);
            report(failures);
        });
    }

    // ── cosh ────────────────────────────────────────────────────────────────

    @Test
    @DisplayName("cosh DOUBLE (legacy SinhDerivative) matches fdlibm up to overflow")
    void coshMatchesFdlibm() {
        List<Double> values = new ArrayList<>();
        for (double v : new double[]{0.0, 1e-300, 1e-8, 0.1, 0.3, 0.3465, 0.3466, 0.5, 1.0, 2.0, 5.0, 21.9, 22.0,
                22.1, 50.0, 100.0, 700.0, 709.7, 709.79, 710.0, 710.4, 711.0, 1e10,
                Double.POSITIVE_INFINITY}) {
            values.add(v);
            values.add(-v);
        }
        for (double v = -30.0; v <= 30.0; v += 0.0371) {
            values.add(v);
        }
        values.add(Double.NaN);
        double[] inputs = toArray(values);
        forEachFp64Device(device -> {
            List<String> failures = new ArrayList<>();
            check(failures, "cosh", device, inputs, run(SinhDerivativeOp::new, inputs), StrictMath::cosh, 3);
            report(failures);
        });
    }

    // ── random family (Box-Muller uses cos) ─────────────────────────────────

    @Test
    @DisplayName("Gaussian, log-normal and truncated-normal DOUBLE generate the requested distributions")
    void gaussianFamilyGeneratesOnDouble() {
        forEachFp64Device(device -> {
            int n = 1 << 16;
            Nd4j.getRandom().setSeed(119L + device);

            INDArray standard = Nd4j.randn(DataType.DOUBLE, (long) n);
            INDArray gaussian = Nd4j.create(DataType.DOUBLE, n);
            Nd4j.getExecutioner().exec(new GaussianDistribution(gaussian, 2.0, 3.0), Nd4j.getRandom());
            INDArray logNormal = Nd4j.create(DataType.DOUBLE, n);
            Nd4j.getExecutioner().exec(new LogNormalDistribution(logNormal, 0.5, 0.25), Nd4j.getRandom());
            INDArray truncated = Nd4j.create(DataType.DOUBLE, n);
            Nd4j.getExecutioner().exec(new TruncatedNormalDistribution(truncated, -1.0, 2.0), Nd4j.getRandom());
            Nd4j.getExecutioner().commit();

            assertEquals(DataType.DOUBLE, standard.dataType(), "randn(DOUBLE) dtype on device " + device);
            assertMoments("randn", device, standard.toDoubleVector(), 0.0, 1.0);
            assertMoments("gaussian(2, 3)", device, gaussian.toDoubleVector(), 2.0, 3.0);

            double[] logged = logNormal.toDoubleVector();
            for (int i = 0; i < logged.length; i++) {
                assertTrue(logged[i] > 0.0 && Double.isFinite(logged[i]),
                        "log-normal value " + i + " on device " + device + " is " + logged[i]);
                logged[i] = Math.log(logged[i]);
            }
            assertMoments("log(lognormal(0.5, 0.25))", device, logged, 0.5, 0.25);

            assertTruncatedNormal(device, truncated.toDoubleVector(), -1.0, 2.0);
        });
    }

    @Test
    @DisplayName("truncated normal FLOAT redraws instead of clamping: bounded, no mass on the bounds, truncated sd")
    void truncatedNormalFloatRedraws() {
        forEachDevice(device -> {
            int n = 1 << 16;
            Nd4j.getRandom().setSeed(4242L + device);
            INDArray truncated = Nd4j.create(DataType.FLOAT, n);
            Nd4j.getExecutioner().exec(new TruncatedNormalDistribution(truncated, 0.5, 1.5), Nd4j.getRandom());
            Nd4j.getExecutioner().commit();
            assertEquals(DataType.FLOAT, truncated.dataType());
            assertTruncatedNormal(device, truncated.toDoubleVector(), 0.5, 1.5);
        });
    }

    // ── binomial / uniform stream parity ───────────────────────────────────

    @Test
    @DisplayName("binomial is CPU's per-trial count: exact stream parity and n p / n p (1 - p) moments")
    void binomialMatchesCpuCountingAlgorithm() {
        forEachDevice(device -> {
            for (DataType type : new DataType[]{DataType.FLOAT, DataType.DOUBLE}) {
                if (type == DataType.DOUBLE && !admitsDouble(device)) {
                    continue;
                }
                int n = 1 << 14;
                int trials = 20;
                double p = 0.3;
                Random random = seededRandom();
                long root = random.rootState();
                long node = random.nodeState();
                INDArray z = Nd4j.create(type, n);
                Nd4j.getExecutioner().exec(new BinomialDistribution(z, trials, p), random);
                Nd4j.getExecutioner().commit();
                double[] got = z.toDoubleVector();

                double threshold = type == DataType.FLOAT ? (double) (float) p : p;
                double sum = 0.0;
                double squares = 0.0;
                List<String> failures = new ArrayList<>();
                for (int e = 0; e < n; e++) {
                    int expected = 0;
                    for (int t = 1; t <= trials; t++) {
                        // special_random_ops.h BinomialDistribution::specialOp: rng->relativeT<T>(e * trials
                        // + t - 1), templated on the output compute type -- (e + 1) * t was the stale
                        // layout the comment there explicitly calls out as wrong. FLOAT draws
                        // relativeT<float>, DOUBLE draws the genuine 52-bit relativeT<double> (not a
                        // widened float -- see ADR-0126's generator section).
                        long index = (long) e * trials + t - 1;
                        double u = type == DataType.DOUBLE ? PhiloxReference.uniformDouble(root, node, index)
                                : counterUniform(root, node, index);
                        if (u < threshold) {
                            expected++;
                        }
                    }
                    if (got[e] != expected && failures.size() < 40) {
                        failures.add(String.format("device %d %s binomial e=%d got %s expected %d", device, type, e,
                                Double.toString(got[e]), expected));
                    }
                    sum += got[e];
                    squares += got[e] * got[e];
                }
                report(failures);
                double mean = sum / n;
                double variance = squares / n - mean * mean;
                // e * trials + t - 1 gives every (e, t) pair its own counter index (no collisions across
                // e), so these bands are a generous margin rather than a correlation correction; the
                // exact per-element parity check above is the strict one.
                assertEquals(trials * p, mean, 10.0 * Math.sqrt(trials * p * (1 - p) / n),
                        type + " binomial mean on device " + device);
                assertEquals(trials * p * (1 - p), variance, 0.1 * trials * p * (1 - p),
                        type + " binomial variance on device " + device);
            }
        });
    }

    @Test
    @DisplayName("per-element-probability binomial reads y[e] for every trial like CPU")
    void binomialPerElementProbabilityMatchesCpu() {
        forEachDevice(device -> {
            int n = 4096;
            int trials = 12;
            float[] probabilities = new float[n];
            for (int e = 0; e < n; e++) {
                probabilities[e] = (e % 101) / 100.0f;
            }
            Random random = seededRandom();
            long root = random.rootState();
            long node = random.nodeState();
            INDArray z = Nd4j.create(DataType.FLOAT, n);
            Nd4j.getExecutioner().exec(new BinomialDistributionEx(z, trials, Nd4j.createFromArray(probabilities)), random);
            Nd4j.getExecutioner().commit();
            double[] got = z.toDoubleVector();
            List<String> failures = new ArrayList<>();
            for (int e = 0; e < n; e++) {
                int expected = 0;
                for (int t = 1; t <= trials; t++) {
                    // special_random_ops.h BinomialDistributionEx::specialOp: rng->relativeT<T>(e * trials
                    // + t - 1); FLOAT here, so counterUniform (relativeT<float>) is the right precision.
                    long index = (long) e * trials + t - 1;
                    if (counterUniform(root, node, index) < probabilities[e]) {
                        expected++;
                    }
                }
                if (got[e] != expected && failures.size() < 40) {
                    failures.add(String.format("device %d binomial(p=%s) e=%d got %s expected %d", device,
                            Float.toString(probabilities[e]), e, Double.toString(got[e]), expected));
                }
            }
            report(failures);
        });
    }

    /**
     * ADR-0126's generator makes relativeT&lt;double&gt; a genuine 52-bit Philox draw (the top 52 bits
     * of words 1 and 0), not a widened relativeT&lt;float&gt; -- no backend widens via float
     * (UniformDistribution::op in random_ops.h
     * calls helper-&gt;relativeT&lt;T&gt;(idx, from, to) templated on the output type, so a DOUBLE output
     * draws relativeT&lt;double&gt; directly). Vulkan must produce that same double-precision stream;
     * from + t * (to - from) is the same IEEE double formula on every backend, so matching t makes
     * the comparison bitwise.
     */
    @Test
    @DisplayName("uniform DOUBLE is the CPU/CUDA stream bit for bit")
    void uniformDoubleMatchesCpuStream() {
        forEachFp64Device(device -> {
            int n = 1 << 15;
            List<String> failures = new ArrayList<>();
            for (double[] range : new double[][]{{0.0, 1.0}, {-2.0, 6.0}}) {
                Random random = seededRandom();
                long root = random.rootState();
                long node = random.nodeState();
                INDArray z = Nd4j.create(DataType.DOUBLE, n);
                Nd4j.getExecutioner().exec(new UniformDistribution(z, range[0], range[1]), random);
                Nd4j.getExecutioner().commit();
                double[] got = z.toDoubleVector();
                for (int e = 0; e < n && failures.size() < 40; e++) {
                    double t = PhiloxReference.uniformDouble(root, node, e);
                    double expected = range[0] + t * (range[1] - range[0]);
                    if (Double.compare(got[e], expected) != 0) {
                        failures.add(String.format("device %d uniform(%s, %s) e=%d got %s expected %s", device,
                                Double.toString(range[0]), Double.toString(range[1]), e, Double.toString(got[e]),
                                Double.toString(expected)));
                    }
                }
            }
            report(failures);
        });
    }

    // ── Poisson / Gamma (legacy random ops 15 / 16) ────────────────────────

    /**
     * Ops 15/16 are CPU/CUDA's CounterSampling (random_ops.h): Knuth below lambda = 10 and PTRS above it, and
     * Marsaglia-Tsang Gamma(alpha, rate beta) with the alpha &lt; 1 boost. The Vulkan lowering must reproduce the
     * same stream element for element (Poisson exactly, Gamma to a few ulp; near-tie decisions are skipped and must
     * stay rare) and hence the distributions' moments. The former ops returned a {0, ~1} coin flip.
     */
    @Test
    @DisplayName("poisson/gamma are CPU's counter-based samplers: stream parity and moments on FLOAT and DOUBLE")
    void poissonGammaMatchCpuCounterSampling() {
        forEachDevice(device -> {
            for (DataType type : new DataType[]{DataType.FLOAT, DataType.DOUBLE}) {
                if (type == DataType.DOUBLE && !admitsDouble(device)) {
                    continue;
                }
                int n = 1 << 16;
                for (double lambda : new double[]{3.5, 40.0}) {
                    double[] got = runRandomParity(device, type, n, "poisson(" + lambda + ")",
                            z -> new PoissonDistribution(z, lambda), (m, e) -> m.poisson(e, n, lambda));
                    CounterSamplingMirror.assertMoments("device " + device + " " + type + " poisson(" + lambda + ")",
                            got, lambda, lambda, lambda * (1 + 3 * lambda));
                }
                for (double[] params : new double[][]{{0.5, 2.0}, {2.5, 0.5}}) {
                    double alpha = params[0];
                    double beta = params[1];
                    double[] got = runRandomParity(device, type, n, "gamma(" + alpha + ", " + beta + ")",
                            z -> new GammaDistribution(z, alpha, beta), (m, e) -> m.gamma(e, n, alpha, beta));
                    double beta2 = beta * beta;
                    CounterSamplingMirror.assertMoments(
                            "device " + device + " " + type + " gamma(" + alpha + ", " + beta + ")", got,
                            alpha / beta, alpha / beta2, 3 * alpha * (alpha + 2) / (beta2 * beta2));
                }

                // Per-element parameters (x), including invalid ones: lambda/alpha <= 0 or NaN give 0.
                int elements = 1 << 14;
                double[] lambdas = new double[elements];
                double[] alphas = new double[elements];
                for (int e = 0; e < elements; e++) {
                    lambdas[e] = e % 97 == 0 ? -1.5 : 0.5 + (e % 64) * 0.75;
                    alphas[e] = e % 89 == 0 ? -0.5 : 0.25 + (e % 40) * 0.2;
                }
                lambdas[1] = Double.NaN;
                alphas[1] = Double.NaN;
                // Built in the case's dtype on the host: a device DOUBLE->FLOAT cast would make the FLOAT case
                // depend on fp64 compute.
                INDArray lambdaArray = Nd4j.create(lambdas, new long[]{elements}, type);
                INDArray alphaArray = Nd4j.create(alphas, new long[]{elements}, type);
                runRandomParity(device, type, elements, "poisson(x)", z -> new PoissonDistribution(z, lambdaArray),
                        (mirror, e) -> mirror.poisson(e, elements, lambdas[e]));
                runRandomParity(device, type, elements, "gamma(x, 1.5)", z -> new GammaDistribution(z, alphaArray, 1.5),
                        (mirror, e) -> mirror.gamma(e, elements, alphas[e], 1.5));
            }
        });
    }

    // ── helpers ─────────────────────────────────────────────────────────────

    /**
     * Runs a random op from the fixed generator states and holds it to {@link CounterSamplingMirror}: every
     * non-fragile element within its tolerance, under 2% fragile. Returns the generated values.
     */
    private static double[] runRandomParity(int device, DataType type, int n, String what,
                                            Function<INDArray, BaseRandomOp> factory,
                                            BiFunction<CounterSamplingMirror, Integer, Sample> expectation) {
        String label = "device " + device + " " + type + " " + what;
        Random random = seededRandom();
        CounterSamplingMirror mirror = CounterSamplingMirror.of(random, type);
        INDArray z = Nd4j.create(type, n);
        Nd4j.getExecutioner().exec(factory.apply(z), random);
        Nd4j.getExecutioner().commit();
        assertEquals(type, z.dataType(), label + " dtype");
        double[] got = z.toDoubleVector();
        Sample[] expected = new Sample[n];
        for (int e = 0; e < n; e++) {
            expected[e] = expectation.apply(mirror, e);
        }
        List<String> failures = new ArrayList<>();
        int fragile = CounterSamplingMirror.collectMismatches(failures, label, got, expected);
        report(failures);
        assertTrue(fragile < n / 50, label + ": " + fragile + " of " + n + " elements had a near-tie decision");
        return got;
    }

    /** sin/cos FLOAT inputs: specials, near-multiples of pi/2 (and the hardest one), every exponent, a dense sweep. */
    private static float[] trigFloatInputs() {
        List<Float> values = new ArrayList<>();
        for (float v : new float[]{0.0f, 1e-30f, 1e-6f, 0.1f, 0.5f, 0.7853981f, 0.7853982f, 1.0f, 1.5707964f, 2.0f,
                3.1415927f, 4.0f, 4.712389f, 10.0f, 100.0f, 355.0f, 1000.5f, 12345.678f, 103993.0f, 1e5f,
                1647099.0f, 2e6f, 1e9f, 1e15f, 1e22f, 1e30f, 1e38f,
                // The binary32 value closest to a multiple of pi/2 (Muller, Elementary Functions).
                Math.scalb(16367173.0f, 72), Float.MAX_VALUE, Float.POSITIVE_INFINITY}) {
            values.add(v);
            values.add(-v);
        }
        // Rounded multiples of pi/2 and their neighbours, where the reduced argument cancels deepest.
        for (double k : new double[]{1, 2, 3, 4, 5, 7, 11, 100, 355, 1000, 12345, 1e5, 710_000, 1e6, 8_388_607,
                1e9, 1e12, 1e20}) {
            float v = (float) (k * Math.PI / 2);
            values.add(v);
            values.add(Math.nextUp(v));
            values.add(Math.nextDown(v));
            values.add(-v);
        }
        for (float mantissa : new float[]{1.0f, 1.37f, Math.nextDown(2.0f)}) {
            for (int exponent = -40; exponent <= 127; exponent++) {
                float v = Math.scalb(mantissa, exponent);
                values.add(v);
                values.add(-v * 1.0000001f);
            }
        }
        for (int i = 0; i < 2048; i++) {
            values.add((i - 1024) * 0.0137f * (1 + i % 7));
        }
        values.add(Float.NaN);
        return toFloatArray(values);
    }

    /** log FLOAT inputs: subnormals, every exponent, around 1, a dense sweep, and +-0 / negatives / +-inf / NaN. */
    private static float[] logFloatInputs() {
        List<Float> values = new ArrayList<>();
        for (float v : new float[]{Float.MIN_VALUE, 3e-44f, 1e-42f, 1e-40f, 5.877472e-39f,
                Math.nextDown(Float.MIN_NORMAL), Float.MIN_NORMAL, 1e-30f, 1e-5f, 0.1f, 0.5f, 0.70710677f, 0.75f,
                1.0f, 1.4142135f, 2.0f, (float) Math.E, 10.0f, 1e10f, 1e30f, Float.MAX_VALUE,
                Float.POSITIVE_INFINITY, 0.0f, -0.0f, -1.0f, -0.5f, -1e-30f, -Float.MIN_VALUE, -Float.MAX_VALUE,
                Float.NEGATIVE_INFINITY, Float.NaN}) {
            values.add(v);
        }
        for (int k = 1; k <= 24; k++) {
            values.add(1.0f + Math.scalb(1.0f, -k));
            values.add(1.0f - Math.scalb(1.0f, -k));
        }
        for (float mantissa : new float[]{1.0f, 1.37f, Math.nextDown(2.0f)}) {
            for (int exponent = -149; exponent <= 127; exponent++) {
                float v = Math.scalb(mantissa, exponent);
                if (v != 0.0f) {
                    values.add(v);
                }
            }
        }
        for (int i = 1; i <= 2000; i++) {
            values.add(i * 0.0137f);
        }
        return toFloatArray(values);
    }

    /** sd_exp&lt;float&gt;: expf of the input clamped to [-88, 88], rounded once to binary32; NaN stays NaN. */
    private static double sdExpFloat(double x) {
        if (Double.isNaN(x)) {
            return Double.NaN;
        }
        return (float) StrictMath.exp(Math.max(-88.0, Math.min(88.0, x)));
    }

    /**
     * exp FLOAT inputs: a dense sweep of [-88, 88], both sides of every round(x / ln2) tie (where the reduced argument
     * reaches +-ln2/2), tiny arguments at every exponent, the subnormal-result band [-88, ln 2^-126] and its edge,
     * past the clamp in both directions (where expf alone would overflow or flush to zero), and +-0 / +-inf / NaN.
     */
    private static float[] expFloatInputs() {
        List<Float> values = new ArrayList<>();
        for (int i = -5087; i <= 5087; i++) {
            values.add(i * 0.0173f);
        }
        for (int k = -127; k <= 127; k++) {
            float tie = (float) ((k + 0.5) * Math.log(2.0));
            values.add(tie);
            values.add(Math.nextUp(tie));
            values.add(Math.nextDown(tie));
        }
        for (int exponent = -149; exponent <= -1; exponent++) {
            float v = Math.scalb(1.37f, exponent);
            if (v != 0.0f) {
                values.add(v);
                values.add(-v);
            }
        }
        for (int i = 0; i <= 512; i++) {
            values.add(-88.0f + i * 0.0013f);
        }
        float lnMinNormal = (float) Math.log(Float.MIN_NORMAL);
        values.add(lnMinNormal);
        values.add(Math.nextUp(lnMinNormal));
        values.add(Math.nextDown(lnMinNormal));
        for (float v : new float[]{88.0f, Math.nextDown(88.0f), Math.nextUp(88.0f), 88.5f, 88.72283f, 89.0f, 90.0f,
                100.0f, 1e10f, Float.MAX_VALUE, Float.POSITIVE_INFINITY}) {
            values.add(v);
            values.add(-v);
        }
        for (float v : new float[]{-87.9f, -103.97208f, -104.0f, -150.0f, 0.0f, -0.0f, Float.MIN_VALUE,
                -Float.MIN_VALUE, Float.NaN}) {
            values.add(v);
        }
        return toFloatArray(values);
    }

    /**
     * sd_expm1: expm1 of the input clamped to [-88, 88] (sd_exp's clamp), NaN stays NaN. checkFloat rounds it once
     * to binary32 for the FLOAT case.
     */
    private static double sdExpm1(double x) {
        if (Double.isNaN(x)) {
            return Double.NaN;
        }
        return StrictMath.expm1(Math.max(-88.0, Math.min(88.0, x)));
    }

    /** sd_log1p&lt;float&gt;: log1pf, with p_log&lt;float&gt;(0) = logf(1e-5f) at x == -1. */
    private static double sdLog1pFloat(double x) {
        return x == -1.0 ? StrictMath.log((float) 1e-5) : StrictMath.log1p(x);
    }

    /** sd_log1p&lt;double&gt;: log1p, with p_log&lt;double&gt;(0) = log(1e-5) at x == -1. */
    private static double sdLog1pDouble(double x) {
        return x == -1.0 ? StrictMath.log(1e-5) : StrictMath.log1p(x);
    }

    /**
     * expm1 FLOAT inputs: the exp set (dense sweep, clamp edges both ways, specials) plus tiny arguments of both signs
     * at every exponent from 2^-149 to 2^-1 (1e-30 .. 1e-3 and beyond, where exp(x) - 1 cancelled), every
     * k*ln2 (the expm1f reduction points) from both sides, and the fdlibm interval edges ln2/2, 1.5 ln2 and 27 ln2.
     */
    private static float[] expm1FloatInputs() {
        List<Float> values = new ArrayList<>();
        for (float v : expFloatInputs()) {
            values.add(v);
        }
        for (float mantissa : new float[]{1.0f, 1.37f, Math.nextDown(2.0f)}) {
            for (int exponent = -149; exponent <= -1; exponent++) {
                float v = Math.scalb(mantissa, exponent);
                if (v != 0.0f) {
                    values.add(v);
                    values.add(-v);
                }
            }
        }
        for (float v : new float[]{1e-30f, 1e-20f, 1e-10f, 1e-8f, 3e-8f, 1e-7f, 1e-6f, 1e-5f, 1e-4f, 1e-3f}) {
            values.add(v);
            values.add(-v);
        }
        for (int k = -127; k <= 127; k++) {
            float point = (float) (k * Math.log(2.0));
            values.add(point);
            values.add(Math.nextUp(point));
            values.add(Math.nextDown(point));
        }
        for (int bits : new int[]{0x3eb17218, 0x3f851592, 0x4195b844}) {
            float edge = Float.intBitsToFloat(bits);
            for (float v : new float[]{edge, Math.nextUp(edge), Math.nextDown(edge)}) {
                values.add(v);
                values.add(-v);
            }
        }
        return toFloatArray(values);
    }

    /**
     * log1p FLOAT inputs: tiny arguments of both signs at every exponent, -(1 - 2^-k) onto -1, -1 itself and values
     * below it (down to -inf), the direct-interval edges sqrt(2) - 1 and 1 - sqrt(2)/2, a sweep of (-1, 27], every
     * exponent up to MAX_VALUE, and +-0 / +inf / NaN.
     */
    private static float[] log1pFloatInputs() {
        List<Float> values = new ArrayList<>();
        for (float mantissa : new float[]{1.0f, 1.37f, Math.nextDown(2.0f)}) {
            for (int exponent = -149; exponent <= 127; exponent++) {
                float v = Math.scalb(mantissa, exponent);
                if (v != 0.0f && !Float.isInfinite(v)) {
                    values.add(v);
                    if (v < 1.0f) {
                        values.add(-v);
                    }
                }
            }
        }
        for (float v : new float[]{1e-30f, 1e-20f, 1e-10f, 1e-8f, 3e-8f, 6e-8f, 1e-7f, 1e-6f, 1e-5f, 1e-4f, 1e-3f}) {
            values.add(v);
            values.add(-v);
        }
        for (int k = 1; k <= 24; k++) {
            values.add(-(1.0f - Math.scalb(1.0f, -k)));
        }
        for (int i = -72; i <= 2000; i++) {
            values.add(i * 0.0137f);
        }
        for (int bits : new int[]{0x3ed413d0, 0x3e95f619}) {
            float edge = Float.intBitsToFloat(bits);
            for (float v : new float[]{edge, Math.nextUp(edge), Math.nextDown(edge)}) {
                values.add(v);
                values.add(-v);
            }
        }
        for (float v : new float[]{-1.0f, -Math.nextUp(1.0f), -1.5f, -2.0f, -1e30f, -Float.MAX_VALUE,
                Float.NEGATIVE_INFINITY, Float.MAX_VALUE, Float.POSITIVE_INFINITY, 0.0f, -0.0f, Float.MIN_VALUE,
                -Float.MIN_VALUE, Float.NaN}) {
            values.add(v);
        }
        return toFloatArray(values);
    }

    /** expm1 DOUBLE inputs: tiny arguments at every exponent, a sweep past the clamp, k*ln2 points, specials. */
    private static double[] expm1DoubleInputs() {
        List<Double> values = new ArrayList<>();
        for (double mantissa : new double[]{1.0, 1.37, Math.nextDown(2.0)}) {
            for (int exponent = -1074; exponent <= -1; exponent += 7) {
                double v = Math.scalb(mantissa, exponent);
                if (v != 0.0) {
                    values.add(v);
                    values.add(-v);
                }
            }
        }
        for (double v : new double[]{1e-300, 1e-30, 1e-17, 1e-16, 1e-10, 1e-5, 1e-3}) {
            values.add(v);
            values.add(-v);
        }
        for (int i = -5200; i <= 5200; i++) {
            values.add(i * 0.01731);
        }
        for (int k = -127; k <= 127; k++) {
            double point = k * Math.log(2.0);
            values.add(point);
            values.add(Math.nextUp(point));
            values.add(Math.nextDown(point));
        }
        for (double v : new double[]{88.0, Math.nextUp(88.0), Math.nextDown(88.0), 100.0, 709.0, 710.0, 1e300,
                Double.MAX_VALUE, Double.POSITIVE_INFINITY}) {
            values.add(v);
            values.add(-v);
        }
        values.add(0.0);
        values.add(-0.0);
        values.add(Double.MIN_VALUE);
        values.add(-Double.MIN_VALUE);
        values.add(Double.NaN);
        return toArray(values);
    }

    /** exp DOUBLE inputs: every k*ln2 lattice point (where the Cody-Waite reduction's r is near 0), fdlibm's
     * e_exp.c overflow/underflow boundary from both sides, a wide exponent sweep, subnormal-producing arguments,
     * and the specials. */
    private static double[] expDoubleInputs() {
        List<Double> values = new ArrayList<>();
        for (int k = -1075; k <= 1075; k++) {
            double point = k * Math.log(2.0);
            values.add(point);
            values.add(Math.nextUp(point));
            values.add(Math.nextDown(point));
        }
        for (double v : new double[]{0.0, 1e-300, 1e-30, 1e-10, 1e-5, 1.0, 700.0, 709.0,
                7.09782712893383973096e+02, Math.nextUp(7.09782712893383973096e+02),
                Math.nextDown(7.09782712893383973096e+02), 710.0, 1000.0,
                -7.45133219101941108420e+02, Math.nextUp(-7.45133219101941108420e+02),
                Math.nextDown(-7.45133219101941108420e+02), -1000.0, 1e300, Double.MAX_VALUE,
                Double.POSITIVE_INFINITY, Double.NEGATIVE_INFINITY}) {
            values.add(v);
            values.add(-v);
        }
        values.add(-0.0);
        values.add(Double.NaN);
        return toArray(values);
    }

    /** log1p DOUBLE inputs: tiny arguments at every exponent, onto -1, -1 and below, every exponent, specials. */
    private static double[] log1pDoubleInputs() {
        List<Double> values = new ArrayList<>();
        for (double mantissa : new double[]{1.0, 1.37, Math.nextDown(2.0)}) {
            for (int exponent = -1074; exponent <= 1023; exponent += 3) {
                double v = Math.scalb(mantissa, exponent);
                if (v != 0.0 && !Double.isInfinite(v)) {
                    values.add(v);
                    if (v < 1.0) {
                        values.add(-v);
                    }
                }
            }
        }
        for (double v : new double[]{1e-300, 1e-30, 1e-17, 1e-16, 1e-10, 1e-5, 1e-3}) {
            values.add(v);
            values.add(-v);
        }
        for (int k = 1; k <= 53; k++) {
            values.add(-(1.0 - Math.scalb(1.0, -k)));
        }
        for (int i = -72; i <= 2000; i++) {
            values.add(i * 0.0137);
        }
        for (double v : new double[]{Math.sqrt(2.0) - 1.0, 1.0 - Math.sqrt(2.0) / 2.0}) {
            for (double w : new double[]{v, Math.nextUp(v), Math.nextDown(v)}) {
                values.add(w);
                values.add(-w);
            }
        }
        for (double v : new double[]{-1.0, -Math.nextUp(1.0), -1.5, -2.0, -1e300, Double.NEGATIVE_INFINITY,
                Double.MAX_VALUE, Double.POSITIVE_INFINITY, 0.0, -0.0, Double.MIN_VALUE, -Double.MIN_VALUE,
                Double.NaN}) {
            values.add(v);
        }
        return toArray(values);
    }

    /**
     * Legacy transform-strict op 16 (SinhDerivative, i.e. cosh). nd4j-api has no class for it; on Vulkan it is the
     * transform that lowers to math.cosh.
     */
    private static final class SinhDerivativeOp extends BaseTransformStrictOp {
        SinhDerivativeOp(INDArray x, INDArray z) {
            super(x, z);
        }

        @Override
        public int opNum() {
            return 16;
        }

        @Override
        public String opName() {
            return "sinh_derivative";
        }

        @Override
        public String onnxName() {
            throw new NoOpNameFoundException("No onnx op found for " + opName());
        }

        @Override
        public String tensorflowName() {
            throw new NoOpNameFoundException("No tensorflow op found for " + opName());
        }

        @Override
        public List<SDVariable> doDiff(List<SDVariable> gradients) {
            throw new UnsupportedOperationException("sinh_derivative is evaluated eagerly in this test only");
        }
    }

    /** sin/cos inputs: specials, near-multiples of pi/2, both sides of the 2^20*pi/2 cutover, every exponent. */
    private static double[] trigInputs() {
        List<Double> values = new ArrayList<>();
        for (double v : new double[]{0.0, 1e-300, 1e-9, 0.1, 0.5, 0.7853981633974483, 1.0, 1.5707963267948966,
                2.0, 3.141592653589793, 4.0, 4.71238898038469, 10.0, 100.0, 355.0, 1000.5, 12345.678, 103993.0,
                1e5, 1647099.0, 1647099.3, 1647100.0, 1.7e6, 2e6, 1e9, 1e15, 1e22, 1e100, 1e300,
                6381956970095103.0 * Math.pow(2.0, 797), Double.MAX_VALUE, Double.POSITIVE_INFINITY}) {
            values.add(v);
            values.add(-v);
        }
        for (double mantissa : new double[]{1.0, 1.37, 1.9999999999999998}) {
            for (int exponent = -40; exponent <= 1023; exponent++) {
                double v = Math.scalb(mantissa, exponent);
                values.add(v);
                values.add(-v * 1.0000001);
            }
        }
        for (int i = 0; i < 2048; i++) {
            values.add((i - 1024) * 0.0137 * (1 + i % 7));
        }
        values.add(Double.NaN);
        return toArray(values);
    }

    private static double[] toArray(List<Double> values) {
        double[] out = new double[values.size()];
        for (int i = 0; i < out.length; i++) {
            out[i] = values.get(i);
        }
        return out;
    }

    private static float[] toFloatArray(List<Float> values) {
        float[] out = new float[values.size()];
        for (int i = 0; i < out.length; i++) {
            out[i] = values.get(i);
        }
        return out;
    }

    private static float[] runFloat(BiFunction<INDArray, INDArray, Op> factory, float[] inputs) {
        INDArray x = Nd4j.createFromArray(inputs);
        INDArray z = Nd4j.create(DataType.FLOAT, inputs.length);
        assertEquals(DataType.FLOAT, x.dataType());
        Nd4j.getExecutioner().exec(factory.apply(x, z));
        Nd4j.getExecutioner().commit();
        return z.toFloatVector();
    }

    /**
     * Float sibling of {@link #check}: the reference is evaluated in binary64 and rounded once to binary32, and the
     * error is measured in binary32 ulps of that rounded reference.
     */
    private static void checkFloat(List<String> failures, String op, int device, float[] inputs, float[] actual,
                                   DoubleUnaryOperator reference, double maxUlps) {
        assertEquals(inputs.length, actual.length, op + " result length");
        for (int i = 0; i < inputs.length; i++) {
            float expected = (float) reference.applyAsDouble(inputs[i]);
            float got = actual[i];
            boolean ok;
            if (Float.isNaN(expected)) {
                ok = Float.isNaN(got);
            } else if (expected == 0.0f || Float.isInfinite(expected)) {
                ok = Float.compare(expected, got) == 0;
            } else {
                ok = Math.abs((double) got - (double) expected) <= maxUlps * Math.ulp(expected);
            }
            if (!ok) {
                double ulps = Math.abs((double) got - (double) expected) / Math.ulp(expected);
                failures.add(String.format("device %d %s FLOAT(%s) = %s, expected %s (%.1f ulp, limit %.0f)",
                        device, op, Float.toString(inputs[i]), Float.toString(got), Float.toString(expected),
                        ulps, maxUlps));
            }
        }
    }

    private static final long ROOT_STATE = 0x5DEECE66DL;
    private static final long NODE_STATE = 0x2545F4914F6CDD1DL;

    /** A generator with fixed states; the kernels mix the low 32 bits of each word, read back via root/nodeState. */
    private static Random seededRandom() {
        Random random = Nd4j.getRandomFactory().getNewRandomInstance(119);
        random.setStates(ROOT_STATE, NODE_STATE);
        return random;
    }

    /**
     * RandomGenerator::relativeT&lt;float&gt;(counter) (libnd4j graph/RandomGenerator.h): Philox4x32-10
     * via {@link PhiloxReference}.
     */
    private static float counterUniform(long root, long node, long counter) {
        return PhiloxReference.uniformFloat(root, node, counter);
    }

    /**
     * N(mean, sigma) truncated at mean +- 2 sigma by redrawing: every value inside the bounds, no pile-up within
     * 1e-3 sigma of either bound (clamping put ~2.3% of the mass on each), no point mass at the mean, and the
     * truncated moments (mean unchanged, sd = 0.8796256685 sigma).
     */
    private static void assertTruncatedNormal(int device, double[] values, double mean, double sigma) {
        int n = values.length;
        double lower = mean - 2 * sigma;
        double upper = mean + 2 * sigma;
        double window = 1e-3 * sigma;
        int nearLower = 0;
        int nearUpper = 0;
        int atMean = 0;
        double sum = 0.0;
        for (int i = 0; i < n; i++) {
            double v = values[i];
            assertTrue(v >= lower && v <= upper, "truncated normal(" + mean + ", " + sigma + ") value " + i
                    + " on device " + device + " is " + v + ", outside mean +- 2 sigma");
            if (v - lower < window) nearLower++;
            if (upper - v < window) nearUpper++;
            if (v == mean) atMean++;
            sum += v;
        }
        // Truncated density at the bounds is phi(2) / (2 Phi(2) - 1) / sigma = 0.0566 / sigma.
        double windowLimit = 5 * 0.0566 * 1e-3 * n + 10;
        assertTrue(nearLower < windowLimit, nearLower + " values within 1e-3 sigma of the lower bound on device " + device);
        assertTrue(nearUpper < windowLimit, nearUpper + " values within 1e-3 sigma of the upper bound on device " + device);
        assertTrue(atMean <= 2, atMean + " values sit exactly on the mean on device " + device);
        double sampleMean = sum / n;
        double squares = 0.0;
        for (double v : values) {
            squares += (v - sampleMean) * (v - sampleMean);
        }
        double sampleStd = Math.sqrt(squares / (n - 1));
        double expectedStd = 0.8796256685 * sigma;
        assertEquals(mean, sampleMean, 5.0 * expectedStd / Math.sqrt(n), "truncated-normal mean on device " + device);
        assertEquals(expectedStd, sampleStd, 0.03 * expectedStd,
                "truncated-normal standard deviation on device " + device);
    }

    private static double[] run(BiFunction<INDArray, INDArray, Op> factory, double[] inputs) {
        INDArray x = Nd4j.createFromArray(inputs);
        INDArray z = Nd4j.create(DataType.DOUBLE, inputs.length);
        assertEquals(DataType.DOUBLE, x.dataType());
        Nd4j.getExecutioner().exec(factory.apply(x, z));
        Nd4j.getExecutioner().commit();
        return z.toDoubleVector();
    }

    /**
     * Collects every element whose result differs from the reference by more than {@code maxUlps} ulps of the
     * reference. NaN must stay NaN; zeros (with their sign) and infinities must match exactly.
     */
    private static void check(List<String> failures, String op, int device, double[] inputs, double[] actual,
                              DoubleUnaryOperator reference, double maxUlps) {
        assertEquals(inputs.length, actual.length, op + " result length");
        for (int i = 0; i < inputs.length; i++) {
            double expected = reference.applyAsDouble(inputs[i]);
            double got = actual[i];
            boolean ok;
            if (Double.isNaN(expected)) {
                ok = Double.isNaN(got);
            } else if (expected == 0.0 || Double.isInfinite(expected)) {
                ok = Double.compare(expected, got) == 0;
            } else {
                ok = Math.abs(got - expected) <= maxUlps * Math.ulp(expected);
            }
            if (!ok) {
                double ulps = Math.abs(got - expected) / Math.ulp(expected);
                failures.add(String.format("device %d %s(%s) = %s, expected %s (%.1f ulp, limit %.0f)",
                        device, op, Double.toString(inputs[i]), Double.toString(got), Double.toString(expected),
                        ulps, maxUlps));
            }
        }
    }

    private static void report(List<String> failures) {
        if (!failures.isEmpty()) {
            int shown = Math.min(failures.size(), 60);
            fail(failures.size() + " element(s) out of tolerance:\n"
                    + String.join("\n", failures.subList(0, shown))
                    + (shown < failures.size() ? "\n..." : ""));
        }
    }

    private static void assertMoments(String what, int device, double[] values, double mean, double stddev) {
        double sum = 0.0;
        for (double v : values) {
            assertTrue(Double.isFinite(v), what + " produced a non-finite value on device " + device);
            sum += v;
        }
        double sampleMean = sum / values.length;
        double squares = 0.0;
        for (double v : values) {
            squares += (v - sampleMean) * (v - sampleMean);
        }
        double sampleStd = Math.sqrt(squares / (values.length - 1));
        // Five standard errors of the mean; 3% of sigma for the sample deviation (~3.5 standard errors at n = 2^16).
        assertEquals(mean, sampleMean, 5.0 * stddev / Math.sqrt(values.length),
                what + " mean on device " + device);
        assertEquals(stddev, sampleStd, 0.03 * stddev, what + " standard deviation on device " + device);
    }

    // ── high-precision erf reference ────────────────────────────────────────

    private static BigDecimal piCache;
    private static int piCacheDigits;

    /** pi to {@code digits} significant digits by Machin's formula. */
    private static synchronized BigDecimal pi(int digits) {
        if (piCache == null || piCacheDigits < digits) {
            MathContext mc = new MathContext(digits + 10, RoundingMode.HALF_EVEN);
            piCache = arctanInverse(5, mc).multiply(BigDecimal.valueOf(16))
                    .subtract(arctanInverse(239, mc).multiply(BigDecimal.valueOf(4)), mc);
            piCacheDigits = digits;
        }
        return piCache.round(new MathContext(digits, RoundingMode.HALF_EVEN));
    }

    /** atan(1/n) = sum (-1)^k / ((2k+1) n^(2k+1)). */
    private static BigDecimal arctanInverse(int n, MathContext mc) {
        BigDecimal nSquared = BigDecimal.valueOf((long) n * n);
        BigDecimal power = BigDecimal.ONE.divide(BigDecimal.valueOf(n), mc);
        BigDecimal threshold = BigDecimal.ONE.movePointLeft(mc.getPrecision() + 2);
        BigDecimal sum = BigDecimal.ZERO;
        for (int k = 0; power.compareTo(threshold) > 0; k++) {
            BigDecimal term = power.divide(BigDecimal.valueOf(2L * k + 1), mc);
            sum = (k % 2 == 0) ? sum.add(term, mc) : sum.subtract(term, mc);
            power = power.divide(nSquared, mc);
        }
        return sum;
    }

    /**
     * erf(x) or erfc(x) correctly rounded to binary64 from the Maclaurin series
     * erf(x) = 2/sqrt(pi) * sum (-1)^n x^(2n+1) / (n! (2n+1)), evaluated with enough digits to absorb the series'
     * e^(x^2) cancellation and still resolve erfc's e^(-x^2) tail.
     */
    private static double erfReference(double x, boolean complement) {
        if (Double.isNaN(x)) {
            return Double.NaN;
        }
        if (x == 0.0) {
            return complement ? 1.0 : x;
        }
        if (Double.isInfinite(x) || Math.abs(x) >= 27.5) {
            if (complement) {
                return x > 0 ? 0.0 : 2.0;
            }
            return x > 0 ? 1.0 : -1.0;
        }
        double x2 = x * x;
        int digits = 50 + (int) Math.ceil(0.87 * x2);
        MathContext mc = new MathContext(digits, RoundingMode.HALF_EVEN);
        BigDecimal bx = new BigDecimal(x);
        BigDecimal bx2 = bx.multiply(bx, mc);
        BigDecimal threshold = BigDecimal.ONE.movePointLeft((int) Math.ceil(0.435 * x2) + 45);
        BigDecimal term = bx;                  // (-1)^n x^(2n+1) / n!
        BigDecimal sum = bx;
        for (int n = 0; ; n++) {
            term = term.multiply(bx2, mc).divide(BigDecimal.valueOf(-(n + 1L)), mc);
            BigDecimal contribution = term.divide(BigDecimal.valueOf(2L * n + 3), mc);
            sum = sum.add(contribution, mc);
            if (n > x2 && contribution.abs().compareTo(threshold) < 0) {
                break;
            }
        }
        BigDecimal twoOverSqrtPi = BigDecimal.valueOf(2).divide(pi(digits).sqrt(mc), mc);
        BigDecimal erf = twoOverSqrtPi.multiply(sum, mc);
        return complement ? BigDecimal.ONE.subtract(erf, mc).doubleValue() : erf.doubleValue();
    }

    // ── devices ─────────────────────────────────────────────────────────────

    /**
     * Runs {@code body} on every Vulkan device that admits DOUBLE compute, then restores the thread's device.
     * Skips the test only when no device admits DOUBLE.
     */
    private void forEachFp64Device(IntConsumer body) {
        Integer previous = Nd4j.getAffinityManager().getDeviceForCurrentThread();
        int admitted = 0;
        try {
            for (int device = 0; device < ops.getAvailableDevices(); device++) {
                useDevice(device);
                if (!admitsDouble(device)) {
                    log.info("Vulkan device {} does not enable shaderFloat64/shaderInt64; skipping it", device);
                    continue;
                }
                admitted++;
                body.accept(device);
            }
        } finally {
            if (previous != null) {
                useDevice(previous);
            }
        }
        assumeTrue(admitted > 0, "No Vulkan device enables shaderFloat64/shaderInt64 (DOUBLE compute)");
    }

    /** Runs {@code body} on every Vulkan device (FLOAT needs no capability gate), then restores the thread's device. */
    private void forEachDevice(IntConsumer body) {
        Integer previous = Nd4j.getAffinityManager().getDeviceForCurrentThread();
        try {
            for (int device = 0; device < ops.getAvailableDevices(); device++) {
                useDevice(device);
                body.accept(device);
            }
        } finally {
            if (previous != null) {
                useDevice(previous);
            }
        }
    }

    private void useDevice(int device) {
        Nd4j.getAffinityManager().setDeviceForCurrentThread(device);
        assertEquals(1, ops.setDevice(device), () -> "setDevice(" + device + "): " + ops.lastErrorMessage());
    }

    /** The device's enabled shaderFloat64 and shaderInt64 features; a probe failure (-1) fails the test. */
    private boolean admitsDouble(int device) {
        return VulkanTestDevices.isFp64Enabled(ops, device);
    }
}
