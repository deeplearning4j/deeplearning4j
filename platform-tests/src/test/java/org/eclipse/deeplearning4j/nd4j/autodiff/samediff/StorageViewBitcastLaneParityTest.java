/* SPDX-License-Identifier: Apache-2.0 */
package org.eclipse.deeplearning4j.nd4j.autodiff.samediff;

import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.diagnostics.DspDiagnostics;
import org.nd4j.autodiff.samediff.execution.BackendPlanManager;
import org.nd4j.autodiff.samediff.execution.DspHandle;
import org.nd4j.autodiff.samediff.execution.DspPlanAssertions;
import org.nd4j.autodiff.samediff.internal.InferenceSession;
import org.nd4j.linalg.api.buffer.DataBuffer;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.custom.BitCast;
import org.nd4j.linalg.factory.Nd4j;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.fail;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * Red/green proof for the storage-view operand (ADRs/0141 - One Meta Emitter.md, section
 * "2026-11-14 A storage-view operand: one operand may be read as the same-width integer of its storage").
 *
 * <p>Equal-width {@code bitcast} from HALF, BFLOAT16 or BOOL, and between two floats of one width
 * (HALF to BFLOAT16 and back), is declined by every compiled lane today and runs natively. The storage-view
 * operand lets every lane run it as a same-width integer identity copy, so the bits of the source reach the
 * result unchanged. This class fails while the lanes decline and passes once they admit and run the cells.
 *
 * <p>Every cell is a lane x (from, to) pair x length x layout. The source is written as raw 8/16/32/64-bit
 * patterns, never by value conversion: -0, the smallest and largest subnormal, one, the largest finite value,
 * both infinities, a quiet NaN with a payload, a SIGNALLING NaN with a payload (all-ones exponent, quiet bit
 * clear, non-zero mantissa), all-ones, BOOL bytes 0x00 0x01 0x02 0x7F 0xFF, then a seeded pseudo-random fill.
 * The expected result is the same raw bytes of the source in logical element order, computed here and never by
 * running the native bitcast, so a native defect cannot hide. Layouts are contiguous 'c', an 'f'-order 2D array,
 * a stepped view (stride 2 over a buffer whose other elements are decoys) and an offset view (an unaligned
 * start inside a larger buffer). Lengths straddle the lengths from which a compiled kernel may take a call over
 * from the native op.
 *
 * <p>Two assertions are independent of each other:
 * <ul>
 *   <li>{@link #storageViewBitcastRunsInLane}: with a lane forced for the segment, the lane must ADMIT the cell
 *       and its result must equal the expectation byte for byte. A decline fails with the lane's own decline
 *       reason; it is never skipped.</li>
 *   <li>{@link #nativeBitcastMatchesRawBits}: the eager native op must also equal the expectation. It stays red
 *       until fixed where the native op is wrong: 16-bit float to 16-bit integer is known to be wrong at 1024
 *       elements and more on the CPU-MLIR eager helper.</li>
 * </ul>
 *
 * <p><b>Cells expected to decline, and why.</b> The equal-width bitcast is a storage-only forward over one
 * signed integer view of the element width, so a lane needs only to hold that integer type. ARM ACL and
 * Android NNAPI hold no 16-bit integer storage, so the view of a 16-bit operand (HALF, BFLOAT16, SHORT,
 * UINT16, in every pair of this class that has one) is declined there, as the LAYOUT program was. oneDNN
 * Graph must give a forwarded output its own copy op: s8/u8 copy through Dequantize/Quantize, a 32-bit view
 * travels as f32 bits where the host's f32 Reorder/StaticReshape are measured bit-exact (a decline must cite
 * that measurement, oneDnnF32CopyFacts), and there is no s16/s64 storage, so it declines the 16- and 64-bit
 * pairs. Those cells are skipped, and only those. Every other lane must admit every cell. A lane that is not installed in the
 * artifact under test skips all of its cells.
 */
@Tag("dsp")
class StorageViewBitcastLaneParityTest {
    private static final String ROW = "bitcast";

    private static final LaneUnderTest[] LANES = {LaneUnderTest.NVRTC, LaneUnderTest.PTX, LaneUnderTest.TRITON,
            LaneUnderTest.CPU_MLIR, LaneUnderTest.VULKAN, LaneUnderTest.ONEDNN_GRAPH, LaneUnderTest.OPENVINO,
            LaneUnderTest.MLX, LaneUnderTest.ARM_ACL, LaneUnderTest.ANDROID_NNAPI};

    private static final DataType[][] PAIRS = {
            {DataType.HALF, DataType.SHORT}, {DataType.HALF, DataType.UINT16},
            {DataType.BFLOAT16, DataType.SHORT}, {DataType.BFLOAT16, DataType.UINT16},
            {DataType.SHORT, DataType.HALF}, {DataType.UINT16, DataType.HALF},
            {DataType.SHORT, DataType.BFLOAT16}, {DataType.UINT16, DataType.BFLOAT16},
            {DataType.HALF, DataType.BFLOAT16}, {DataType.BFLOAT16, DataType.HALF},
            {DataType.BOOL, DataType.BYTE}, {DataType.BOOL, DataType.UBYTE}, {DataType.BYTE, DataType.BOOL},
            // regression guard: pairs that already run
            {DataType.FLOAT, DataType.INT}, {DataType.INT, DataType.FLOAT},
            {DataType.DOUBLE, DataType.LONG}, {DataType.LONG, DataType.DOUBLE}};

    private static final int[] LENGTHS = {7, 1023, 1024, 1025, 4096};

    /** Element offset of the offset layout: not a multiple of any vector width, so its start is unaligned. */
    private static final int VIEW_OFFSET = 3;

    private enum Layout {
        CONTIGUOUS_C("c"), F_ORDER("f"), STEPPED("stepped"), OFFSET("offset");

        final String label;

        Layout(String label) {
            this.label = label;
        }
    }

    private static final class Case {
        final LaneUnderTest lane; // null for the eager native cell
        final DataType from, to;
        final int length;
        final Layout layout;

        Case(LaneUnderTest lane, DataType from, DataType to, int length, Layout layout) {
            this.lane = lane;
            this.from = from;
            this.to = to;
            this.length = length;
            this.layout = layout;
        }

        @Override
        public String toString() {
            return (lane == null ? "NATIVE" : lane.name()) + "/" + from + "->" + to + "/n" + length + "/"
                    + layout.label;
        }
    }

    static Stream<Case> laneCases() {
        List<Case> cases = new ArrayList<>();
        for (LaneUnderTest lane : LANES)
            for (DataType[] pair : PAIRS)
                for (int length : LENGTHS)
                    for (Layout layout : Layout.values())
                        cases.add(new Case(lane, pair[0], pair[1], length, layout));
        return cases.stream();
    }

    static Stream<Case> nativeCases() {
        List<Case> cases = new ArrayList<>();
        for (DataType[] pair : PAIRS)
            for (int length : LENGTHS)
                for (Layout layout : Layout.values())
                    cases.add(new Case(null, pair[0], pair[1], length, layout));
        return cases.stream();
    }

    // ---------------------------------------------------------------- raw bit patterns

    private static long[] specialsOf(DataType type) {
        switch (type) {
            case HALF:
                // sNaN 0x7d55 (quiet bit 0x200 clear), qNaN 0x7e55, -0, +0, min/max subnormal, 1.0, max finite, +-Inf, all ones
                return new long[]{0x7d55L, 0x7e55L, 0x8000L, 0x0000L, 0x0001L, 0x03ffL, 0x3c00L, 0x7bffL, 0x7c00L,
                        0xfc00L, 0xffffL};
            case BFLOAT16:
                // sNaN 0x7f95 (quiet bit 0x40 clear), qNaN 0x7fd5
                return new long[]{0x7f95L, 0x7fd5L, 0x8000L, 0x0000L, 0x0001L, 0x007fL, 0x3f80L, 0x7f7fL, 0x7f80L,
                        0xff80L, 0xffffL};
            case FLOAT:
                return new long[]{0x7fa00015L, 0x7fc00015L, 0x80000000L, 0x00000000L, 0x00000001L, 0x007fffffL,
                        0x3f800000L, 0x7f7fffffL, 0x7f800000L, 0xff800000L, 0xffffffffL};
            case DOUBLE:
                return new long[]{0x7ff4000000000015L, 0x7ff8000000000015L, 0x8000000000000000L, 0L, 1L,
                        0x000fffffffffffffL, 0x3ff0000000000000L, 0x7fefffffffffffffL, 0x7ff0000000000000L,
                        0xfff0000000000000L, -1L};
            default:
                throw new IllegalArgumentException("Not a float type of this test: " + type);
        }
    }

    /** The cases that decide each pair: the float types' own special values, or the BOOL bytes. */
    private static long[] specials(DataType from, DataType to) {
        List<long[]> parts = new ArrayList<>();
        if (from.isFPType()) parts.add(specialsOf(from));
        if (to.isFPType()) parts.add(specialsOf(to));
        if (parts.isEmpty()) parts.add(new long[]{0x00L, 0x01L, 0x02L, 0x7fL, 0xffL});
        int total = 0;
        for (long[] part : parts) total += part.length;
        long[] all = new long[total];
        int at = 0;
        for (long[] part : parts) {
            System.arraycopy(part, 0, all, at, part.length);
            at += part.length;
        }
        return all;
    }

    /** Deterministic raw patterns of the source width: the specials first, then at a stride, else seeded noise. */
    private static long[] patterns(DataType from, DataType to, int length) {
        int bits = from.width() * 8;
        long mask = bits == 64 ? -1L : (1L << bits) - 1;
        long[] specials = specials(from, to);
        long[] patterns = new long[length];
        long state = 0x9E3779B97F4A7C15L ^ ((long) from.toInt() << 40) ^ ((long) to.toInt() << 20) ^ length;
        for (int i = 0; i < length; i++) {
            state += 0x9E3779B97F4A7C15L;
            long z = state;
            z = (z ^ (z >>> 30)) * 0xBF58476D1CE4E5B9L;
            z = (z ^ (z >>> 27)) * 0x94D049BB133111EBL;
            z ^= z >>> 31;
            long pattern = z & mask;
            if (i < specials.length) pattern = specials[i] & mask;
            else if (i % 53 == 0) pattern = specials[(i / 53) % specials.length] & mask;
            patterns[i] = pattern;
        }
        return patterns;
    }

    /** Raw bytes of {@code patterns} at the given element width in the platform's byte order, position 0. */
    private static ByteBuffer rawBuffer(long[] patterns, int width) {
        ByteBuffer bytes = ByteBuffer.allocateDirect(patterns.length * width).order(ByteOrder.nativeOrder());
        for (long pattern : patterns) {
            switch (width) {
                case 1:
                    bytes.put((byte) pattern);
                    break;
                case 2:
                    bytes.putShort((short) pattern);
                    break;
                case 4:
                    bytes.putInt((int) pattern);
                    break;
                case 8:
                    bytes.putLong(pattern);
                    break;
                default:
                    throw new IllegalArgumentException("Unsupported element width: " + width);
            }
        }
        bytes.rewind();
        return bytes;
    }

    /** The expected result: the source's raw bytes in logical element order. */
    private static byte[] expectedBytes(long[] patterns, int width) {
        byte[] expected = new byte[patterns.length * width];
        rawBuffer(patterns, width).get(expected);
        return expected;
    }

    // ---------------------------------------------------------------- layouts

    /** A source array whose logical elements are exactly {@code patterns}, in the requested layout. */
    private static final class Source implements AutoCloseable {
        final INDArray array;

        Source(INDArray array) {
            this.array = array;
        }

        @Override
        public void close() {
            array.close();
        }
    }

    private static long decoy(int i, long mask) {
        return (0x5A5A5A5A5A5A5A5AL ^ (i * 0x9E3779B1L)) & mask;
    }

    private static int balancedRows(int n) {
        for (int rows = (int) Math.sqrt(n); rows > 1; --rows)
            if (n % rows == 0) return rows;
        return 1;
    }

    private static Source source(DataType type, long[] patterns, Layout layout) {
        int n = patterns.length;
        int width = type.width();
        long mask = width == 8 ? -1L : (1L << (width * 8)) - 1;
        long[] physical;
        long[] shape;
        long[] strides;
        long offset = 0;
        char order = 'c';
        switch (layout) {
            case CONTIGUOUS_C:
                physical = patterns;
                shape = new long[]{n};
                strides = new long[]{1};
                break;
            case F_ORDER: {
                int rows = balancedRows(n);
                int cols = n / rows;
                physical = new long[n];
                // logical element (i, j) is patterns[i * cols + j]; column-major storage puts it at i + j * rows
                for (int i = 0; i < rows; ++i)
                    for (int j = 0; j < cols; ++j)
                        physical[i + j * rows] = patterns[i * cols + j];
                shape = new long[]{rows, cols};
                strides = new long[]{1, rows};
                order = 'f';
                break;
            }
            case STEPPED:
                physical = new long[2 * n];
                for (int i = 0; i < n; ++i) {
                    physical[2 * i] = patterns[i];
                    physical[2 * i + 1] = decoy(i, mask);
                }
                shape = new long[]{n};
                strides = new long[]{2};
                break;
            case OFFSET:
                physical = new long[VIEW_OFFSET + n + 5];
                for (int i = 0; i < physical.length; ++i) physical[i] = decoy(i, mask);
                System.arraycopy(patterns, 0, physical, VIEW_OFFSET, n);
                shape = new long[]{n};
                strides = new long[]{1};
                offset = VIEW_OFFSET;
                break;
            default:
                throw new IllegalArgumentException("Unknown layout " + layout);
        }
        DataBuffer buffer = Nd4j.createBuffer(rawBuffer(physical, width), type, (long) physical.length);
        return new Source(Nd4j.create(buffer, shape, strides, offset, order));
    }

    // ---------------------------------------------------------------- comparison

    private static byte[] bytesOf(INDArray array, int width) {
        try (INDArray dense = array.dup('c')) {
            ByteBuffer bytes = dense.data().asNio();
            byte[] out = new byte[Math.toIntExact(dense.length() * width)];
            for (int b = 0; b < out.length; ++b) out[b] = bytes.get(b);
            return out;
        }
    }

    private static String hex(byte[] bytes, int from, int width) {
        StringBuilder text = new StringBuilder("0x");
        for (int b = 0; b < width; ++b) text.append(String.format("%02x", bytes[from + b] & 0xff));
        return text.append(" (memory order)").toString();
    }

    private static void assertBits(String context, byte[] expected, INDArray actual, DataType to, long[] shape) {
        assertNotNull(actual, context + ": no result");
        assertEquals(to, actual.dataType(), context + ": result dtype");
        assertArrayEquals(shape, actual.shape(), context + ": result shape");
        int width = to.width();
        byte[] got = bytesOf(actual, width);
        assertEquals(expected.length, got.length, context + ": result byte length");
        for (int b = 0; b < expected.length; ++b) {
            if (expected[b] != got[b]) {
                int element = b / width;
                fail(context + ": element " + element + " should hold " + hex(expected, element * width, width)
                        + " but holds " + hex(got, element * width, width));
            }
        }
    }

    // ---------------------------------------------------------------- lane selection

    private static String backendName(LaneUnderTest lane) {
        String tagged = lane.segmentBackendName();
        if (tagged != null) return tagged;
        switch (lane) {
            case TRITON:
                return Nd4j.backends().isCudaAvailable() ? "Triton GPU" : "Triton CPU";
            case ONEDNN_GRAPH:
                return "OneDNN Graph";
            case MLX:
                return "MLX Apple Silicon";
            case VULKAN:
                return "Vulkan";
            case NVRTC:
                return "NVRTC";
            case PTX:
                return "PTX Template";
            default:
                throw new IllegalStateException("No backend binding for lane " + lane);
        }
    }

    /**
     * A lane that holds no integer storage of the view's width declines the view: ACL and NNAPI hold no
     * 16-bit integer, oneDNN Graph holds neither a 16-bit nor a 64-bit integer (its logical tensors are
     * s8/u8/s32 among the integers). Declining there is the correct outcome.
     */
    private static boolean mayDecline(Case c, String refusal) {
        if (c.lane == LaneUnderTest.ARM_ACL || c.lane == LaneUnderTest.ANDROID_NNAPI) return c.from.width() == 2;
        if (c.lane == LaneUnderTest.ONEDNN_GRAPH) {
            // A 32-bit view is carried as f32 bits only where this host's f32 copy forms are measured
            // bit-exact; its decline must say that measurement refused it.
            if (c.from.width() == 4) return refusal.contains("oneDnnF32CopyFacts");
            return c.from.width() != 1;
        }
        return false;
    }

    // ---------------------------------------------------------------- tests

    @ParameterizedTest(name = "{0}")
    @MethodSource("laneCases")
    void storageViewBitcastRunsInLane(Case c) {
        LaneUnderTest lane = c.lane;
        lane.requireRunnable();
        String target = backendName(lane);
        long[] patterns = patterns(c.from, c.to, c.length);
        byte[] expected = expectedBytes(patterns, c.to.width());
        boolean dsp = InferenceSession.isDynamicShapePlanEnabled();
        boolean helpers = Nd4j.getEnvironment().helpersAllowed();
        Runnable restoreLane = lane.applyEnvironment();
        boolean frozenConstantFolding = Nd4j.getEnvironment().dspFrozenConstantFolding();
        Nd4j.getEnvironment().setDspFrozenConstantFolding(false);
        try (Source source = source(c.from, patterns, c.layout); SameDiff sd = SameDiff.create();
             DspDiagnostics.Scope diagnostics = DspDiagnostics.scope(DspDiagnostics.ALL)) {
            InferenceSession.setDynamicShapePlanEnabled(true);
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);
            Nd4j.getEnvironment().allowHelpers(false);
            long[] shape = source.array.shape();
            SDVariable in = sd.placeHolder("in", c.from, shape);
            SDVariable out = new BitCast(sd, in, c.to).outputVariable();
            String outName = out.name();
            Map<String, INDArray> feeds = new LinkedHashMap<>();
            feeds.put("in", source.array);
            DspDiagnostics.clear();
            sd.output(feeds, outName);
            DspHandle handle = sd.dsp();
            DspPlanCompilation.requireCompiled(handle, c.toString());
            if (lane != LaneUnderTest.VULKAN) {
                // names the lane in the plan's priority first: the explicit-only lanes join a plan's
                // candidates only then; skips only when this build does not provide the lane's runtime
                DspPlanCompilation.requireSegmentBackend(handle, target);
                String refusal = null;
                for (int segment = 0; segment < handle.numSegments(); ++segment) {
                    try {
                        BackendPlanManager.setSegmentBackendOverride(handle.getNativePlanHandle(), segment, target);
                    } catch (IllegalStateException declined) {
                        if (refusal == null) refusal = "segment " + segment + ": " + declined.getMessage();
                        continue;
                    }
                    handle.invalidateSegmentCache(segment);
                }
                if (refusal != null) {
                    assumeTrue(!mayDecline(c, refusal), c + ": " + lane + " has no exact storage or copy for this integer "
                            + "view width, so declining the view is the correct outcome (" + refusal + ")");
                    fail(c + ": the lane declined the equal-width bitcast, the storage-view operand must admit it: "
                            + refusal);
                }
            }
            Map<String, INDArray> actual = DspPlanCompilation.executeUntilLaneExecuted(handle,
                    () -> sd.output(feeds, outName), c.toString());
            DspPlanAssertions.assertAllSegmentsCompiledWith(sd, target, c.toString());
            assertBits(c.toString(), expected, actual.get(outName), c.to, shape);
            lane.assertEmittedInLane(handle, ROW, DspDiagnostics.getJsonReport(), c.toString());
        } finally {
            restoreLane.run();
            Nd4j.getEnvironment().setDspFrozenConstantFolding(frozenConstantFolding);
            Nd4j.getEnvironment().allowHelpers(helpers);
            InferenceSession.setDynamicShapePlanEnabled(dsp);
        }
    }

    @ParameterizedTest(name = "{0}")
    @MethodSource("nativeCases")
    void nativeBitcastMatchesRawBits(Case c) {
        long[] patterns = patterns(c.from, c.to, c.length);
        byte[] expected = expectedBytes(patterns, c.to.width());
        try (Source source = source(c.from, patterns, c.layout);
             INDArray result = Nd4j.create(c.to, source.array.shape())) {
            Nd4j.exec(new BitCast(source.array, c.to, result));
            assertBits(c.toString(), expected, result, c.to, source.array.shape());
        }
    }

    // ---------------------------------------------------------------- DSP replay

    /** The half bits of a whole number below 2048, which every half holds exactly. */
    private static long halfBitsOfInteger(int value) {
        if (value == 0) return 0;
        int exponent = 31 - Integer.numberOfLeadingZeros(value);
        int mantissa = (value - (1 << exponent)) << (10 - exponent);
        return ((exponent + 15) << 10) | mantissa;
    }

    /**
     * A HALF producer feeds {@code bitcast(HALF -> SHORT)}, its output feeds {@code bitcast(SHORT -> HALF)}, and
     * a HALF consumer reads that. The graph runs repeatedly with the same shapes and new values, so later calls
     * replay the frozen plan; every output is byte-exact on every call. Whole-number inputs keep the HALF
     * arithmetic exact, so the expected bits are known without running any half arithmetic: a bitcast that
     * widened the value (the SHORT would hold the value, not the bits) is caught by the SHORT output.
     */
    @Test
    void halfProducerBitcastRoundTripConsumerReplaysByteExact() {
        final int n = 1025;
        boolean dsp = InferenceSession.isDynamicShapePlanEnabled();
        boolean helpers = Nd4j.getEnvironment().helpersAllowed();
        boolean frozenConstantFolding = Nd4j.getEnvironment().dspFrozenConstantFolding();
        Nd4j.getEnvironment().setDspFrozenConstantFolding(false);
        try (SameDiff sd = SameDiff.create(); DspDiagnostics.Scope diagnostics = DspDiagnostics.scope(DspDiagnostics.ALL)) {
            InferenceSession.setDynamicShapePlanEnabled(true);
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);
            Nd4j.getEnvironment().allowHelpers(false);
            SDVariable a = sd.placeHolder("a", DataType.HALF, n);
            SDVariable b = sd.placeHolder("b", DataType.HALF, n);
            SDVariable sum = a.add(b);
            SDVariable bits = new BitCast(sd, sum, DataType.SHORT).outputVariable();
            SDVariable back = new BitCast(sd, bits, DataType.HALF).outputVariable();
            SDVariable consumed = back.add(b);
            String[] names = {bits.name(), back.name(), consumed.name()};
            long[] shape = {n};
            int[] run = {0};
            Runnable oneRun = () -> {
                int r = run[0]++;
                long[] aBits = new long[n], bBits = new long[n], sumBits = new long[n], consumedBits = new long[n];
                for (int i = 0; i < n; ++i) {
                    int av = (i * 3 + r * 7) % 500;
                    int bv = (i * 5 + r * 11) % 400;
                    aBits[i] = halfBitsOfInteger(av);
                    bBits[i] = halfBitsOfInteger(bv);
                    sumBits[i] = halfBitsOfInteger(av + bv);
                    consumedBits[i] = halfBitsOfInteger(av + 2 * bv);
                }
                String context = "half round trip, call " + r;
                try (Source aSource = source(DataType.HALF, aBits, Layout.CONTIGUOUS_C);
                     Source bSource = source(DataType.HALF, bBits, Layout.CONTIGUOUS_C)) {
                    Map<String, INDArray> feeds = new LinkedHashMap<>();
                    feeds.put("a", aSource.array);
                    feeds.put("b", bSource.array);
                    Map<String, INDArray> outputs = sd.output(feeds, names);
                    assertBits(context + " (SHORT)", expectedBytes(sumBits, 2), outputs.get(names[0]),
                            DataType.SHORT, shape);
                    assertBits(context + " (HALF after the round trip)", expectedBytes(sumBits, 2),
                            outputs.get(names[1]), DataType.HALF, shape);
                    assertBits(context + " (HALF consumer)", expectedBytes(consumedBits, 2), outputs.get(names[2]),
                            DataType.HALF, shape);
                }
            };
            oneRun.run();
            DspHandle handle = sd.dsp();
            DspPlanCompilation.requireCompiled(handle, "half round trip");
            // the calls that follow reuse the shapes with new values, until every segment has executed compiled
            DspPlanCompilation.executeUntilLaneExecuted(handle, () -> {
                oneRun.run();
                return Boolean.TRUE;
            }, "half round trip");
            DspPlanAssertions.assertNoSegmentFailures(sd, "half round trip");
        } finally {
            Nd4j.getEnvironment().setDspFrozenConstantFolding(frozenConstantFolding);
            Nd4j.getEnvironment().allowHelpers(helpers);
            InferenceSession.setDynamicShapePlanEnabled(dsp);
        }
    }
}
