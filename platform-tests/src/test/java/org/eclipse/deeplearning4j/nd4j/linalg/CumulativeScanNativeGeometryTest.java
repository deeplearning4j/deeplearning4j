/*
 * Copyright (c) Eclipse Deeplearning4j
 * SPDX-License-Identifier: Apache-2.0
 */
package org.eclipse.deeplearning4j.nd4j.linalg;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assertions.fail;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Random;
import java.util.regex.Matcher;
import java.util.regex.Pattern;
import java.util.stream.Stream;

import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.api.ops.executioner.OpExecutioner;
import org.nd4j.linalg.api.ops.impl.transforms.custom.CumProd;
import org.nd4j.linalg.api.ops.impl.transforms.custom.CumSum;
import org.nd4j.linalg.factory.Nd4j;

/**
 * INC-b74c4b64e8f9: the tiled prefix scan's fold order is derived ONCE (kernelspec deriveScanBlock) and every lane
 * folds in it.
 *
 * <p>Value rows: cumsum/cumprod over [rows=3, L] along axis 1, L = 4/37/64, FLOAT/DOUBLE, forward/reverse,
 * inclusive/exclusive. Each is compared BIT FOR BIT with a Java IEEE model. Java float/double arithmetic is IEEE with
 * no contraction, and native CUDA builds with --fmad=false.
 * <ul>
 *   <li>nd4j-cuda: the tiled model of prefixScanKernel (prefix.cu:96-187) at the derived geometry. This is GREEN
 *   before and after the fix: CUDA's geometry is unchanged on warp-32 devices (the native-bits guard).</li>
 *   <li>nd4j-vulkan: the same tiled model. RED on the old code: the shared plan ran 256x15 (F32) / 256x7 (F64) at
 *   every length, where native runs 32x1 at L=4 and 32x2 at L=37/64. GREEN after the fix.</li>
 *   <li>nd4j-native (CPU): the serial model (helpers/cpu/prefix.cpp:62-94), unchanged by the fix.</li>
 * </ul>
 *
 * <p>Source pins:
 * <ul>
 *   <li>the derivation idioms are absent from the 3 caller files. ScanBlock.cpp must hold the derivation; prefix.cu,
 *   ScanStageHooks.h and ProgramPrimitives.cpp (every caller of deriveScanBlock/resolveScanBlock) must call one of
 *   them and contain none of the idioms. A new scan-geometry caller joins that set in the same change. RED on the old
 *   code: prefix.cu derived it itself, from the device warp.</li>
 *   <li>LaunchDims' prefix_scan env names and defaults equal ScanBlock.cpp's, so the two base readers cannot drift.</li>
 * </ul>
 */
@DisplayName("Cumulative scan: one geometry derivation, every lane folds in it (INC-b74c4b64e8f9)")
public class CumulativeScanNativeGeometryTest {

    /** The declared scan granularity: 32 on every device (390bde ruling (A); native no longer reads the warp). */
    private static final long GRANULARITY = 32;
    private static final long DEFAULT_THREADS = 256;
    private static final long DEFAULT_SHARED_BUDGET = 16384;
    private static final int ROWS = 3;
    private static final long SEED = 20261117L;

    // ---- geometry: the derivation deriveScanBlock holds (ScanBlock.cpp) ---------------------------------------

    /** {threads, itemsPerThread}, for lineLength > 0 (deriveScanBlock throws on an empty line). */
    static long[] geometry(long lineLength, long accBytes) {
        long threads = DEFAULT_THREADS;
        long items = DEFAULT_SHARED_BUDGET / (threads * accBytes) - 1;
        if (items < 1) items = 1;
        if (items > 1 && items % 2 == 0) --items;
        long needed = (lineLength + items - 1) / items;
        long neededGroups = ((needed + GRANULARITY - 1) / GRANULARITY) * GRANULARITY;
        if (neededGroups < threads) threads = neededGroups;
        long filled = (lineLength + threads - 1) / threads;
        if (filled < items) items = filled;
        return new long[] {threads, items};
    }

    @Test
    void derivedGeometryAtTheIncidentLengths() {
        // F32 (4-byte AccT) and F64 (8-byte AccT) both shrink to whole 32-thread groups on short lines.
        assertGeometry(4, 4, 32, 1);
        assertGeometry(37, 4, 32, 2);
        assertGeometry(64, 4, 32, 2);
        assertGeometry(37, 8, 32, 2);
        assertGeometry(64, 8, 32, 2);
        // Long lines keep the full block: 256 x 15 (F32), 256 x 7 (F64).
        assertGeometry(256L * 15 * 4, 4, 256, 15);
        assertGeometry(256L * 7 * 4, 8, 256, 7);
    }

    private static void assertGeometry(long length, long accBytes, long threads, long items) {
        long[] g = geometry(length, accBytes);
        assertEquals(threads, g[0], "threads at L=" + length + " acc=" + accBytes);
        assertEquals(items, g[1], "itemsPerThread at L=" + length + " acc=" + accBytes);
    }

    // ---- value rows -------------------------------------------------------------------------------------------

    static Stream<Arguments> cases() {
        List<Arguments> out = new ArrayList<>();
        for (DataType dtype : new DataType[] {DataType.FLOAT, DataType.DOUBLE})
            for (boolean product : new boolean[] {false, true})
                for (int length : new int[] {4, 37, 64})
                    for (boolean exclusive : new boolean[] {false, true})
                        for (boolean reverse : new boolean[] {false, true})
                            out.add(Arguments.of(dtype, product, length, exclusive, reverse));
        return out.stream();
    }

    @ParameterizedTest(name = "{0} {1} L={2} exclusive={3} reverse={4}")
    @MethodSource("cases")
    void scanBitsEqualTheLaneModel(DataType dtype, boolean product, int length, boolean exclusive, boolean reverse) {
        OpExecutioner.ExecutionerType backend = Nd4j.getExecutioner().type();
        boolean serial = backend == OpExecutioner.ExecutionerType.NATIVE_CPU;
        assumeTrue(serial || backend == OpExecutioner.ExecutionerType.CUDA
                        || backend == OpExecutioner.ExecutionerType.VULKAN,
                "cumsum/cumprod geometry rows cover nd4j-native, nd4j-cuda and nd4j-vulkan; backend is " + backend);

        double[][] values = inputs(product, length);
        INDArray in = Nd4j.create(values).castTo(dtype);
        DynamicCustomOp op = product ? new CumProd(in, exclusive, reverse, 1) : new CumSum(in, exclusive, reverse, 1);
        INDArray actual = Nd4j.exec(op)[0];

        for (int r = 0; r < ROWS; r++) {
            if (dtype == DataType.FLOAT) {
                float[] line = new float[length];
                for (int i = 0; i < length; i++) line[i] = in.getFloat(r, i);
                float[] expected = serial ? serialF(line, product, exclusive, reverse)
                        : tiledF(line, product, exclusive, reverse);
                for (int i = 0; i < length; i++) {
                    int want = Float.floatToRawIntBits(expected[i]);
                    int got = Float.floatToRawIntBits(actual.getFloat(r, i));
                    if (want != got) fail(mismatch(backend, dtype, product, length, exclusive, reverse, r, i,
                            Integer.toHexString(want), Integer.toHexString(got)));
                }
            } else {
                double[] line = new double[length];
                for (int i = 0; i < length; i++) line[i] = in.getDouble(r, i);
                double[] expected = serial ? serialD(line, product, exclusive, reverse)
                        : tiledD(line, product, exclusive, reverse);
                for (int i = 0; i < length; i++) {
                    long want = Double.doubleToRawLongBits(expected[i]);
                    long got = Double.doubleToRawLongBits(actual.getDouble(r, i));
                    if (want != got) fail(mismatch(backend, dtype, product, length, exclusive, reverse, r, i,
                            Long.toHexString(want), Long.toHexString(got)));
                }
            }
        }
    }

    private static String mismatch(OpExecutioner.ExecutionerType backend, DataType dtype, boolean product, int length,
                                   boolean exclusive, boolean reverse, int row, int index, String want, String got) {
        long[] g = geometry(length, dtype == DataType.FLOAT ? 4 : 8);
        return backend + " " + dtype + (product ? " cumprod" : " cumsum") + " L=" + length + " exclusive="
                + exclusive + " reverse=" + reverse + " row " + row + " [" + index + "]: model 0x" + want
                + " (geometry " + g[0] + "x" + g[1] + ") vs backend 0x" + got;
    }

    /** Non-dyadic values, so the association shows in the bits; cumprod factors stay near 1 to avoid underflow. */
    private static double[][] inputs(boolean product, int length) {
        Random random = new Random(SEED + length * 31L + (product ? 7 : 0));
        double[][] v = new double[ROWS][length];
        for (int r = 0; r < ROWS; r++)
            for (int i = 0; i < length; i++)
                v[r][i] = product ? 1.0 + 0.1 * random.nextGaussian() : random.nextGaussian();
        return v;
    }

    // ---- the tiled model: prefixScanKernel, prefix.cu:96-187, one line ----------------------------------------

    static float[] tiledF(float[] x, boolean product, boolean exclusive, boolean reverse) {
        int n = x.length;
        long[] g = geometry(n, 4);
        int threads = (int) g[0], items = (int) g[1], tileSize = threads * items;
        float identity = product ? 1.0f : 0.0f;
        float[] tile = new float[tileSize], totals = new float[threads], z = new float[n];
        float carry = identity;
        for (int tileStart = 0; tileStart < n; tileStart += tileSize) {
            for (int slot = 0; slot < tileSize; slot++) {           // 1. striped load
                int pos = tileStart + slot;
                tile[slot] = pos < n ? x[reverse ? n - 1 - pos : pos] : identity;
            }
            for (int t = 0; t < threads; t++) {                     // 2. per-thread inclusive segment scan
                float running = identity;
                for (int k = 0; k < items; k++) {
                    running = product ? running * tile[t * items + k] : running + tile[t * items + k];
                    tile[t * items + k] = running;
                }
                totals[t] = running;
            }
            for (int d = 1; d < threads; d <<= 1) {                 // 3. Kogge-Stone over the totals (synchronous)
                float[] next = totals.clone();
                for (int t = d; t < threads; t++)
                    next[t] = product ? totals[t - d] * totals[t] : totals[t - d] + totals[t];
                totals = next;
            }
            float tileTotal = totals[threads - 1];
            for (int t = 0; t < threads; t++) {                     // 4. carry + earlier segments
                float earlier = t > 0 ? totals[t - 1] : identity;
                float base = product ? carry * earlier : carry + earlier;
                float previous = base;
                for (int k = 0; k < items; k++) {
                    float inclusive = product ? base * tile[t * items + k] : base + tile[t * items + k];
                    tile[t * items + k] = exclusive ? previous : inclusive;
                    previous = inclusive;
                }
            }
            carry = product ? carry * tileTotal : carry + tileTotal;
            for (int slot = 0; slot < tileSize; slot++) {           // 5. striped store
                int pos = tileStart + slot;
                if (pos < n) z[reverse ? n - 1 - pos : pos] = tile[slot];
            }
        }
        return z;
    }

    static double[] tiledD(double[] x, boolean product, boolean exclusive, boolean reverse) {
        int n = x.length;
        long[] g = geometry(n, 8);
        int threads = (int) g[0], items = (int) g[1], tileSize = threads * items;
        double identity = product ? 1.0 : 0.0;
        double[] tile = new double[tileSize], totals = new double[threads], z = new double[n];
        double carry = identity;
        for (int tileStart = 0; tileStart < n; tileStart += tileSize) {
            for (int slot = 0; slot < tileSize; slot++) {
                int pos = tileStart + slot;
                tile[slot] = pos < n ? x[reverse ? n - 1 - pos : pos] : identity;
            }
            for (int t = 0; t < threads; t++) {
                double running = identity;
                for (int k = 0; k < items; k++) {
                    running = product ? running * tile[t * items + k] : running + tile[t * items + k];
                    tile[t * items + k] = running;
                }
                totals[t] = running;
            }
            for (int d = 1; d < threads; d <<= 1) {
                double[] next = totals.clone();
                for (int t = d; t < threads; t++)
                    next[t] = product ? totals[t - d] * totals[t] : totals[t - d] + totals[t];
                totals = next;
            }
            double tileTotal = totals[threads - 1];
            for (int t = 0; t < threads; t++) {
                double earlier = t > 0 ? totals[t - 1] : identity;
                double base = product ? carry * earlier : carry + earlier;
                double previous = base;
                for (int k = 0; k < items; k++) {
                    double inclusive = product ? base * tile[t * items + k] : base + tile[t * items + k];
                    tile[t * items + k] = exclusive ? previous : inclusive;
                    previous = inclusive;
                }
            }
            carry = product ? carry * tileTotal : carry + tileTotal;
            for (int slot = 0; slot < tileSize; slot++) {
                int pos = tileStart + slot;
                if (pos < n) z[reverse ? n - 1 - pos : pos] = tile[slot];
            }
        }
        return z;
    }

    // ---- the serial model: helpers/cpu/prefix.cpp:62-94 ------------------------------------------------------

    static float[] serialF(float[] x, boolean product, boolean exclusive, boolean reverse) {
        int n = x.length;
        float[] z = new float[n];
        float prev = product ? 1.0f : 0.0f, sum = prev;
        for (int s = 0; s < n; s++) {
            int e = reverse ? n - 1 - s : s;
            sum = product ? sum * x[e] : sum + x[e];
            if (!exclusive) prev = sum;
            z[e] = prev;
            prev = sum;
        }
        return z;
    }

    static double[] serialD(double[] x, boolean product, boolean exclusive, boolean reverse) {
        int n = x.length;
        double[] z = new double[n];
        double prev = product ? 1.0 : 0.0, sum = prev;
        for (int s = 0; s < n; s++) {
            int e = reverse ? n - 1 - s : s;
            sum = product ? sum * x[e] : sum + x[e];
            if (!exclusive) prev = sum;
            z[e] = prev;
            prev = sum;
        }
        return z;
    }

    // ---- empty inputs: every caller returns before deriving geometry ------------------------------------------

    static Stream<Arguments> emptyCases() {
        List<Arguments> out = new ArrayList<>();
        for (long[] shape : new long[][] {{3, 0}, {0, 5}})
            for (DataType dtype : new DataType[] {DataType.FLOAT, DataType.DOUBLE})
                for (boolean product : new boolean[] {false, true})
                    for (boolean exclusive : new boolean[] {false, true})
                        for (boolean reverse : new boolean[] {false, true})
                            out.add(Arguments.of(shape, dtype, product, exclusive, reverse));
        return out.stream();
    }

    /**
     * deriveScanBlock throws on an empty line. prefix.cu's callers (the numLines == 0 || lineLength == 0 returns,
     * for cumsum/cumprod and for cumprod_bp) and the lane gates (ScanStageHooks.h planOf and ProgramPrimitives.cpp
     * conditionsOfScan, count > 0) return before deriving. So an empty input still succeeds with an empty output of
     * the input's shape and type, and never reaches the throw.
     */
    @ParameterizedTest(name = "{0} {1} {2} exclusive={3} reverse={4}")
    @MethodSource("emptyCases")
    void emptyInputsNeverDeriveGeometry(long[] shape, DataType dtype, boolean product, boolean exclusive,
                                        boolean reverse) {
        OpExecutioner.ExecutionerType backend = Nd4j.getExecutioner().type();
        assumeTrue(backend == OpExecutioner.ExecutionerType.NATIVE_CPU
                        || backend == OpExecutioner.ExecutionerType.CUDA
                        || backend == OpExecutioner.ExecutionerType.VULKAN,
                "cumsum/cumprod empty-input rows cover nd4j-native, nd4j-cuda and nd4j-vulkan; backend is " + backend);
        INDArray in = Nd4j.create(dtype, shape);
        DynamicCustomOp op = product ? new CumProd(in, exclusive, reverse, 1) : new CumSum(in, exclusive, reverse, 1);
        INDArray out = Nd4j.exec(op)[0];
        assertTrue(out.isEmpty(), "empty input gives an empty output");
        assertEquals(dtype, out.dataType());
        assertArrayEquals(shape, out.shape(), "empty output keeps the input's shape");
    }

    // ---- source pins -------------------------------------------------------------------------------------------

    private static Path repoRoot() {
        return Path.of("").toAbsolutePath().normalize().resolve("..").normalize();
    }

    private static String source(String relative) throws IOException {
        return Files.readString(repoRoot().resolve(relative));
    }

    /** The derivation idioms; only deriveScanBlock may contain them. */
    private static final String[] DERIVATION_IDIOMS = {"% 2 == 0", "filledPerThread", "cudaDevAttrWarpSize"};

    @Test
    void geometryIsDerivedOnlyInScanBlock() throws IOException {
        String scanBlock = source("libnd4j/include/graph/kernelspec/impl/ScanBlock.cpp");
        assertTrue(scanBlock.contains("ScanBlock deriveScanBlock("), "ScanBlock.cpp defines deriveScanBlock");
        assertTrue(scanBlock.contains("filledPerThread"), "the short-line clamp lives in deriveScanBlock");

        String prefix = source("libnd4j/include/ops/declarable/helpers/cuda/prefix.cu");
        assertTrue(prefix.contains("getLaunchDims(\"prefix_scan\")"),
                "prefix.cu takes its base from LaunchDims (AGENTS.md)");
        assertTrue(prefix.contains("deriveScanBlock("), "prefix.cu derives through deriveScanBlock");
        for (String idiom : DERIVATION_IDIOMS)
            assertFalse(prefix.contains(idiom), "prefix.cu re-derives scan geometry ('" + idiom + "')");

        for (String consumer : new String[] {"libnd4j/include/graph/kernelspec/ScanStageHooks.h",
                "libnd4j/include/graph/kernelspec/impl/ProgramPrimitives.cpp"}) {
            String text = source(consumer);
            assertTrue(text.contains("resolveScanBlock("), consumer + " obtains geometry from resolveScanBlock");
            for (String idiom : DERIVATION_IDIOMS)
                assertFalse(text.contains(idiom), consumer + " re-derives scan geometry ('" + idiom + "')");
        }
    }

    @Test
    void launchDimsAndScanBlockReadTheSameBase() throws IOException {
        Map<String, Long> launchDims = new LinkedHashMap<>();
        Matcher macro = Pattern.compile(
                "#define\\s+\\w+_PREFIX_SCAN\\s+getEnvVariable\\(\"(\\w+_PREFIX_SCAN)\",\\s*(\\d+)\\)")
                .matcher(source("libnd4j/include/execution/cuda/LaunchDims.h"));
        while (macro.find()) launchDims.put(macro.group(1), Long.parseLong(macro.group(2)));

        Map<String, Long> scanBlock = new LinkedHashMap<>();
        Matcher env = Pattern.compile("envOr\\(\"(\\w+_PREFIX_SCAN)\",\\s*(\\d+)\\)")
                .matcher(source("libnd4j/include/graph/kernelspec/impl/ScanBlock.cpp"));
        while (env.find()) scanBlock.put(env.group(1), Long.parseLong(env.group(2)));

        assertEquals(3, launchDims.size(), "LaunchDims declares GRID/BLOCK/SHARED_MEM_SIZE_PREFIX_SCAN: " + launchDims);
        assertEquals(launchDims, scanBlock, "LaunchDims prefix_scan base == ScanBlock.cpp base");
    }
}
