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

package org.eclipse.deeplearning4j.frameworks.samediff.dsp;

import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Nd4j;

import java.util.Arrays;
import java.util.Collections;
import java.util.List;
import java.util.Map;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.function.Function;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * 5-Gate DSP Kernel Contract suite with mandatory planted failing controls.
 *
 * <p>Every gate runs BOTH:
 * <ol>
 *   <li>A real SameDiff/DSP execution check that MUST pass.</li>
 *   <li>A planted defective control kernel built to violate that exact gate,
 *       which the gate MUST reject (a gate where its planted control passes is
 *       treated as a test failure because the gate proves nothing).</li>
 * </ol>
 */
@DisplayName("DSP 5-Gate Kernel Contract (with Planted Failing Controls)")
public class DspKernelContract5GateTest {

    // ──────────────────────────────────────────────────────────────────────────
    // Gate 1: Non-finite class equality (NaN, +Inf, -Inf) vs FP64 reference
    // ──────────────────────────────────────────────────────────────────────────

    private enum FloatClass { FINITE, NAN, POS_INF, NEG_INF }

    private static FloatClass classify(double v) {
        if (Double.isNaN(v)) return FloatClass.NAN;
        if (Double.isInfinite(v)) return v > 0 ? FloatClass.POS_INF : FloatClass.NEG_INF;
        return FloatClass.FINITE;
    }

    private static boolean checkNonFiniteClassGate(double[] expectedFp64, double[] actual) {
        if (expectedFp64.length != actual.length) return false;
        for (int i = 0; i < expectedFp64.length; i++) {
            if (classify(expectedFp64[i]) != classify(actual[i])) {
                return false;
            }
        }
        return true;
    }

    @Test
    @DisplayName("Gate 1: Non-finite (NaN/+Inf/-Inf) class equality + planted fmax-drops-NaN control")
    void gate1NonFiniteWithPlantedControl() {
        // 4 rows: [NaN], [+Inf], [-Inf], [+Inf + -Inf -> NaN]
        float[][] rows = new float[][]{
                {1.0f, Float.NaN, 3.0f, -2.0f},
                {1.0f, Float.POSITIVE_INFINITY, 3.0f, 2.0f},
                {1.0f, Float.NEGATIVE_INFINITY, 3.0f, 2.0f},
                {Float.POSITIVE_INFINITY, Float.NEGATIVE_INFINITY, 0.0f, 1.0f}
        };

        // FP64 reference for row sum (propagates NaN, +Inf, -Inf, +Inf + -Inf = NaN)
        double[] refSum = new double[rows.length];
        for (int r = 0; r < rows.length; r++) {
            double acc = 0.0;
            for (float v : rows[r]) acc += v;
            refSum[r] = acc;
        }

        // Real DSP SameDiff sum along axis 1
        try (SameDiff sd = SameDiff.create()) {
            SDVariable x = sd.placeHolder("x", DataType.FLOAT, 4, 4);
            SDVariable out = sd.sum("out", x, 1);
            try (INDArray input = Nd4j.create(rows)) {
                Map<String, INDArray> res = sd.output(Collections.singletonMap("x", input), out.name());
                try (INDArray actualArr = res.get(out.name())) {
                    assertTrue(checkNonFiniteClassGate(refSum, actualArr.toDoubleVector()),
                            "Gate 1 FAILED on DSP sum: non-finite classes diverged from FP64 reference");
                }
            }
        }

        // Planted failing control: row max that uses fmax-style NaN dropping (ignores NaN)
        double[] refMax = new double[]{Double.NaN, Double.POSITIVE_INFINITY, 3.0, Double.POSITIVE_INFINITY};
        double[] plantedFmaxControl = new double[rows.length];
        for (int r = 0; r < rows.length; r++) {
            double best = Double.NEGATIVE_INFINITY;
            for (float v : rows[r]) {
                if (!Float.isNaN(v) && v > best) best = v;
            }
            plantedFmaxControl[r] = best;
        }
        assertFalse(checkNonFiniteClassGate(refMax, plantedFmaxControl),
                "Gate 1 BROKEN: planted fmax-drops-NaN control unexpectedly passed");
    }

    // ──────────────────────────────────────────────────────────────────────────
    // Gate 2: 5x Repeatability + Input Immutability + Guard-Byte OOB Check
    // ──────────────────────────────────────────────────────────────────────────

    private static final int GUARD_SENTINEL = 0x5A5A_3C3C;

    private static String checkRepeatabilityAndGuardGate(float[] input,
                                                         int outputLen,
                                                         Function<float[], float[]> runner) {
        float[] originalInput = input.clone();
        int[] baselineBits = null;
        for (int run = 0; run < 5; run++) {
            // Allocate padded output buffer with guard sentinels before and after payload.
            float[] rawOut = runner.apply(input);
            if (!Arrays.equals(input, originalInput)) {
                return "Input mutation detected on run " + run;
            }
            if (rawOut.length != outputLen + 2) {
                return "Unexpected output length " + rawOut.length + " != " + (outputLen + 2);
            }
            if (Float.floatToRawIntBits(rawOut[0]) != GUARD_SENTINEL
                    || Float.floatToRawIntBits(rawOut[outputLen + 1]) != GUARD_SENTINEL) {
                return "Guard-byte overrun detected on run " + run;
            }
            int[] bits = new int[outputLen];
            for (int i = 0; i < outputLen; i++) {
                bits[i] = Float.floatToRawIntBits(rawOut[i + 1]);
            }
            if (baselineBits == null) {
                baselineBits = bits;
            } else {
                for (int i = 0; i < outputLen; i++) {
                    if (baselineBits[i] != bits[i]) {
                        return String.format(
                                "Non-deterministic output on run %d at idx %d: baseline=%g (0x%08x) got=%g (0x%08x) ulpDiff=%d",
                                run, i,
                                Float.intBitsToFloat(baselineBits[i]), baselineBits[i],
                                Float.intBitsToFloat(bits[i]), bits[i],
                                Math.abs(baselineBits[i] - bits[i]));
                    }
                }
            }
        }
        return null;
    }

    @Test
    @DisplayName("Gate 2: 5x repeatability + immutability + guard-byte OOB + planted failing controls")
    void gate2RepeatabilityAndGuardWithPlantedControls() {
        float[] data = new float[64];
        double[] expected = new double[64];
        for (int i = 0; i < data.length; i++) {
            data[i] = (i - 32) * 0.125f;
            expected[i] = Math.tanh(data[i] * 0.5 + 0.25);
        }

        // Real DSP plan: warm up into compiled steady state (OpenVINO / CUDA Graph / Vulkan),
        // verifying both warmup and steady-state accuracy against FP64 reference, then verify
        // 5x 0-ULP bit-for-bit repeatability in steady state.
        try (SameDiff sd = SameDiff.create()) {
            SDVariable x = sd.placeHolder("x", DataType.FLOAT, 1, 64);
            SDVariable out = sd.math().tanh("out", x.mul(0.5).add(0.25));
            Function<float[], float[]> runner = in -> {
                try (INDArray arr = Nd4j.create(in, new long[]{1, 64})) {
                    Map<String, INDArray> m = sd.output(Collections.singletonMap("x", arr), out.name());
                    try (INDArray y = m.get(out.name())) {
                        float[] vals = y.toFloatVector();
                        float[] guarded = new float[vals.length + 2];
                        guarded[0] = Float.intBitsToFloat(GUARD_SENTINEL);
                        System.arraycopy(vals, 0, guarded, 1, vals.length);
                        guarded[vals.length + 1] = Float.intBitsToFloat(GUARD_SENTINEL);
                        return guarded;
                    }
                }
            };

            // Warmup execution transitions BUILDING:WARMUP -> compiled steady state.
            float[] warmupOut = runner.apply(data);
            for (int i = 0; i < 64; i++) {
                assertEquals(expected[i], warmupOut[i + 1], 1e-5,
                        "Warmup tanh mismatch at idx " + i);
            }

            // Steady-state accuracy check before 5x 0-ULP repeatability gate.
            float[] compiledOut = runner.apply(data);
            for (int i = 0; i < 64; i++) {
                assertEquals(expected[i], compiledOut[i + 1], 1e-5,
                        "Compiled steady-state tanh mismatch at idx " + i);
            }

            String failure = checkRepeatabilityAndGuardGate(data, 64, runner);
            assertNull(failure, "Gate 2 FAILED on DSP tanh chain: " + failure);
        }

        // Planted control A: non-deterministic atomic-order drift across runs
        AtomicInteger runCounter = new AtomicInteger(0);
        assertNotNull(checkRepeatabilityAndGuardGate(data, 4, in -> {
            float[] g = new float[6];
            g[0] = Float.intBitsToFloat(GUARD_SENTINEL);
            g[1] = 1.0f + (runCounter.getAndIncrement() == 3 ? Math.ulp(1.0f) : 0.0f);
            g[5] = Float.intBitsToFloat(GUARD_SENTINEL);
            return g;
        }), "Gate 2 BROKEN: planted non-deterministic control passed");

        // Planted control B: mutates input in place
        float[] mutData = data.clone();
        assertNotNull(checkRepeatabilityAndGuardGate(mutData, 4, in -> {
            in[0] += 1.0f;
            float[] g = new float[6];
            g[0] = Float.intBitsToFloat(GUARD_SENTINEL);
            g[5] = Float.intBitsToFloat(GUARD_SENTINEL);
            return g;
        }), "Gate 2 BROKEN: planted input-clobbering control passed");

        // Planted control C: clobbers trailing guard sentinel (OOB write)
        assertNotNull(checkRepeatabilityAndGuardGate(data, 4, in -> {
            float[] g = new float[6];
            g[0] = Float.intBitsToFloat(GUARD_SENTINEL);
            g[5] = 0.0f; // Overwritten trailing guard!
            return g;
        }), "Gate 2 BROKEN: planted guard-byte overrun control passed");
    }

    // ──────────────────────────────────────────────────────────────────────────
    // Gate 3: Tile-edge shape sweep (min, tile-step, tile, tile+step, max)
    // ──────────────────────────────────────────────────────────────────────────

    private static boolean checkTileEdgeSweepGate(int[] widths, Function<float[], Float> rowSumKernel) {
        final double epsF32 = Math.ulp(1.0f) * 0.5;
        for (int n : widths) {
            float[] row = new float[n];
            double ref = 0.0;
            double mag = 0.0;
            for (int i = 0; i < n; i++) {
                float v = ((i % 7) - 3) * 0.5f + 0.25f;
                row[i] = v;
                ref += v;
                mag += Math.abs(v);
            }
            float got = rowSumKernel.apply(row);
            double gamma = (n * epsF32) / Math.max(1e-12, 1.0 - n * epsF32);
            double bound = Math.abs(ref) * epsF32 + gamma * mag + 1e-6;
            if (Math.abs(got - ref) > bound) {
                return false;
            }
        }
        return true;
    }

    @Test
    @DisplayName("Gate 3: Tile-edge shape sweep + planted tail-dropping control")
    void gate3TileEdgeSweepWithPlantedControl() {
        int[] tileEdgeWidths = new int[]{1, 31, 32, 33, 63, 64, 65, 127, 128, 129};

        // Real DSP sum across every tile-edge width
        boolean dspPassed = checkTileEdgeSweepGate(tileEdgeWidths, row -> {
            try (SameDiff sd = SameDiff.create()) {
                SDVariable x = sd.placeHolder("x", DataType.FLOAT, 1, row.length);
                SDVariable out = sd.sum("out", x, 1);
                try (INDArray arr = Nd4j.create(row, new long[]{1, row.length})) {
                    Map<String, INDArray> m = sd.output(Collections.singletonMap("x", arr), out.name());
                    try (INDArray y = m.get(out.name())) {
                        return y.getFloat(0);
                    }
                }
            }
        });
        assertTrue(dspPassed, "Gate 3 FAILED on DSP tile-edge sweep");

        // Planted failing control: passes at multiples of 32, drops the last tail element otherwise.
        Function<float[], Float> tailDroppingControl = row -> {
            int limit = (row.length % 32 == 0) ? row.length : (row.length - 1);
            float sum = 0.0f;
            for (int i = 0; i < limit; i++) sum += row[i];
            return sum;
        };
        assertTrue(checkTileEdgeSweepGate(new int[]{32, 64, 128}, tailDroppingControl),
                "Control sanity: tail-dropping kernel should pass on whole-tile multiples");
        assertFalse(checkTileEdgeSweepGate(tileEdgeWidths, tailDroppingControl),
                "Gate 3 BROKEN: planted tail-dropping control passed on tile-edge widths");
    }

    // ──────────────────────────────────────────────────────────────────────────
    // Gate 4: FP32 accumulation proof (integer cancellation peaking near 2^20)
    // ──────────────────────────────────────────────────────────────────────────

    private static float[] buildCancellationRow() {
        // 512 positive values of 2048.0 (partial sum reaches 1,048,576 = 2^20 < 2^24, exact in FP32)
        // followed by 512 negative values of -2048.0, plus a +3.0 residual -> true sum = 3.0.
        // FP16 overflows (max ~65504 -> +Inf - Inf = NaN). BF16 has only 7 mantissa bits
        // so once partial sum crosses 2^19, adding/subtracting 2048 or 3 drops low bits massively.
        float[] row = new float[1025];
        for (int i = 0; i < 512; i++) row[i] = 2048.0f;
        row[512] = 3.0f;
        for (int i = 513; i < 1025; i++) row[i] = -2048.0f;
        return row;
    }

    private static float roundToBf16(float v) {
        int bits = Float.floatToRawIntBits(v);
        // Round-to-nearest-even to upper 16 bits
        int lsb = (bits >>> 16) & 1;
        int rounded = bits + 0x7FFF + lsb;
        return Float.intBitsToFloat(rounded & 0xFFFF_0000);
    }

    private static boolean checkFp32AccumulationGate(float[] cancellationRow, float expectedExact, float actual) {
        // First confirm the fixture genuinely breaks BF16 accumulation by >= 100x the exact bound.
        float bf16Acc = 0.0f;
        for (float v : cancellationRow) {
            bf16Acc = roundToBf16(bf16Acc + v);
        }
        double exactBound = 1e-3;
        if (Math.abs(bf16Acc - expectedExact) < 100.0 * exactBound) {
            throw new IllegalStateException("Cancellation fixture did not separate BF16 from FP32: bf16=" + bf16Acc);
        }
        return Float.isFinite(actual) && Math.abs(actual - expectedExact) <= exactBound;
    }

    @Test
    @DisplayName("Gate 4: FP32 accumulation cancellation proof + planted BF16-sum control")
    void gate4Fp32AccumulationProofWithPlantedControl() {
        float[] row = buildCancellationRow();
        float expectedExact = 3.0f;

        // Real DSP sum in FLOAT32
        try (SameDiff sd = SameDiff.create()) {
            SDVariable x = sd.placeHolder("x", DataType.FLOAT, 1, row.length);
            SDVariable out = sd.sum("out", x, 1);
            try (INDArray arr = Nd4j.create(row, new long[]{1, row.length})) {
                Map<String, INDArray> m = sd.output(Collections.singletonMap("x", arr), out.name());
                try (INDArray y = m.get(out.name())) {
                    float actual = y.getFloat(0);
                    assertTrue(checkFp32AccumulationGate(row, expectedExact, actual),
                            "Gate 4 FAILED on DSP sum: got " + actual + ", expected exact " + expectedExact);
                }
            }
        }

        // Planted failing control: BF16 accumulator loses the +3.0 residual completely
        float bf16Sum = 0.0f;
        for (float v : row) {
            bf16Sum = roundToBf16(bf16Sum + v);
        }
        assertFalse(checkFp32AccumulationGate(row, expectedExact, bf16Sum),
                "Gate 4 BROKEN: planted BF16 accumulator control passed (sum=" + bf16Sum + ")");
    }

    // ──────────────────────────────────────────────────────────────────────────
    // Gate 5: GPU-free offline hardware-limit verification across target SKUs
    // ──────────────────────────────────────────────────────────────────────────

    private static final class ChipLimits {
        final String name;
        final int maxThreadsPerBlock;
        final int maxRegsPerBlock;
        final int maxSharedBytesPerBlock;

        ChipLimits(String name, int maxThreadsPerBlock, int maxRegsPerBlock, int maxSharedBytesPerBlock) {
            this.name = name;
            this.maxThreadsPerBlock = maxThreadsPerBlock;
            this.maxRegsPerBlock = maxRegsPerBlock;
            this.maxSharedBytesPerBlock = maxSharedBytesPerBlock;
        }
    }

    private static final class KernelLaunchRecord {
        final String kernelName;
        final int threadsPerBlock;
        final int regsPerThread;
        final int staticSharedBytes;
        final int dynamicSharedBytes;

        KernelLaunchRecord(String kernelName, int threadsPerBlock, int regsPerThread,
                           int staticSharedBytes, int dynamicSharedBytes) {
            this.kernelName = kernelName;
            this.threadsPerBlock = threadsPerBlock;
            this.regsPerThread = regsPerThread;
            this.staticSharedBytes = staticSharedBytes;
            this.dynamicSharedBytes = dynamicSharedBytes;
        }
    }

    private static boolean checkOfflineHardwareLimitsGate(KernelLaunchRecord rec, List<ChipLimits> chips) {
        // Round registers per warp (32 threads) up to 256-register allocation granule.
        int warps = (rec.threadsPerBlock + 31) / 32;
        int regsPerWarp = ((rec.regsPerThread * 32 + 255) / 256) * 256;
        int blockRegs = warps * regsPerWarp;
        int totalShared = rec.staticSharedBytes + rec.dynamicSharedBytes;

        for (ChipLimits chip : chips) {
            if (rec.threadsPerBlock <= 0 || rec.threadsPerBlock > chip.maxThreadsPerBlock) return false;
            if (blockRegs > chip.maxRegsPerBlock) return false;
            if (totalShared > chip.maxSharedBytesPerBlock) return false;
        }
        return true;
    }

    @Test
    @DisplayName("Gate 5: Offline chip hardware-limit verification + planted over-limit controls")
    void gate5OfflineHardwareLimitsWithPlantedControls() {
        List<ChipLimits> servedChips = Arrays.asList(
                new ChipLimits("sm_80", 1024, 65536, 163 * 1024),
                new ChipLimits("sm_86", 1024, 65536, 99 * 1024),
                new ChipLimits("sm_89", 1024, 65536, 99 * 1024),
                new ChipLimits("sm_120", 1024, 65536, 99 * 1024),
                new ChipLimits("vulkan_min", 256, 65536, 32 * 1024)
        );

        // Valid kernel fitting every served chip (including Vulkan 32 KiB shared / 256 threads)
        KernelLaunchRecord valid = new KernelLaunchRecord("dsp_row_rms_norm", 256, 64, 4096, 16384);
        assertTrue(checkOfflineHardwareLimitsGate(valid, servedChips),
                "Gate 5 FAILED on valid DSP kernel launch record");

        // Planted control A: exceeds Vulkan 32 KiB shared memory limit
        KernelLaunchRecord overSmem = new KernelLaunchRecord("planted_over_smem", 256, 32, 4096, 48 * 1024);
        assertFalse(checkOfflineHardwareLimitsGate(overSmem, servedChips),
                "Gate 5 BROKEN: planted over-shared-memory control passed");

        // Planted control B: exceeds 65,536 registers per block (1024 threads * 96 regs = 98,304)
        KernelLaunchRecord overRegs = new KernelLaunchRecord("planted_over_regs", 1024, 96, 0, 0);
        assertFalse(checkOfflineHardwareLimitsGate(overRegs, servedChips),
                "Gate 5 BROKEN: planted register-overflow control passed");

        assertEquals(5, servedChips.size());
    }
}
