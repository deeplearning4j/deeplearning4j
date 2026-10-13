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
package org.eclipse.deeplearning4j.nd4j.linalg.compression;

import org.bytedeco.javacpp.IntPointer;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;
import org.nd4j.linalg.api.buffer.DataBuffer;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.buffer.DataTypeEx;
import org.nd4j.linalg.api.concurrency.AffinityManager;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.compression.CompressedDataBuffer;
import org.nd4j.linalg.compression.CompressionDescriptor;
import org.nd4j.linalg.compression.CompressionType;
import org.nd4j.linalg.factory.Nd4j;

import java.util.Arrays;
import java.util.concurrent.atomic.AtomicReference;

import static org.junit.jupiter.api.Assertions.*;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * Contract tests for {@code NDArrayFactory#convertDataEx}, backed by native {@code convertTypes}.
 *
 * <p>convertTypes takes {@link DataTypeEx} ordinals (FLOAT8=0 INT8=1 UINT8=2 FLOAT16=3 INT16=4
 * UINT16=5 FLOAT=6 DOUBLE=7 THRESHOLD=8 FTHRESHOLD=9). Since 0ab6236295 the native side decoded
 * them as sd::DataType ordinals (FLOAT became sd DOUBLE, DOUBLE became sd INT8, INT8 became BOOL,
 * UINT8 became FLOAT8, INT16 became HALF2, UINT16 became FLOAT32, THRESHOLD became INT16), looped on
 * the host over CUDA device pointers, dropped the THRESHOLD encodings, and reported unsupported
 * pairs only with a printf. Each test names the old behaviour it fails on.
 *
 * <p>On device backends every plain buffer is placed on the device first so the conversion runs
 * on device memory (the CUDA device path); on CPU the placement is a no-op.
 */
@DisplayName("convertDataEx / convertTypes DataTypeEx contract")
public class ConvertDataExContractTest {

    /** Prefill for targets so a conversion that silently does nothing cannot pass. */
    private static final double SENTINEL = 99.0;

    private static boolean isCuda() {
        return Nd4j.getBackend().getClass().getSimpleName().contains("JCublas");
    }

    private static void placeOnDevice(INDArray array) {
        if (!Nd4j.getEnvironment().isCPU())
            Nd4j.getAffinityManager().ensureLocation(array, AffinityManager.Location.DEVICE);
    }

    private static INDArray convert(INDArray source, DataTypeEx from, DataTypeEx to, DataType targetType) {
        INDArray target = sentinelTarget(source.length(), targetType);
        placeOnDevice(source);
        placeOnDevice(target);
        Nd4j.getNDArrayFactory().convertDataEx(from, source.data(), to, target.data());
        return target;
    }

    /**
     * {@link Nd4j#valueArrayOf} fills a freshly allocated buffer through the generic scalar-assign
     * path ({@code BaseScalarOp} -> {@code BaseDataBuffer#put(float[])}), and FLOAT8 deliberately
     * never implements that path on any backend: FP8 storage is raw e4m3 bytes (see
     * {@code Float8Buffer#directCreationUnsupported}, CUDA/Vulkan FLOAT8 buffers sharing the plain
     * {@code ByteIndexer}), and every other place in this codebase that enumerates data types
     * (DataTypeTest, DataBufferTests) likewise skips FLOAT8 for {@code ones}/scalar-fill and instead
     * builds FP8 data through a native conversion. So for a FLOAT8 target, build the sentinel by
     * running the same FLOAT -> FLOAT8 native conversion this suite already verifies elsewhere: the
     * E4M3FN encoding of {@link #SENTINEL} (99.0) does not collide with any expected value asserted
     * below, so a conversion that silently does nothing still cannot pass.
     */
    private static INDArray sentinelTarget(long length, DataType targetType) {
        if (targetType != DataType.FLOAT8)
            return Nd4j.valueArrayOf(new long[]{length}, SENTINEL, targetType);

        INDArray sentinelSource = Nd4j.valueArrayOf(new long[]{length}, SENTINEL, DataType.FLOAT);
        INDArray target = Nd4j.create(DataType.FLOAT8, length);
        placeOnDevice(sentinelSource);
        placeOnDevice(target);
        Nd4j.getNDArrayFactory().convertDataEx(DataTypeEx.FLOAT, sentinelSource.data(), DataTypeEx.FLOAT8, target.data());
        return target;
    }

    private static float[] asFloats(INDArray array) {
        return array.castTo(DataType.FLOAT).toFloatVector();
    }

    /** Header {capacity, N, threshold bits, 0} followed by capacity entry slots. */
    private static IntPointer thresholdHeader(int capacity, long n, float threshold) {
        IntPointer encoded = new IntPointer(4L + capacity);
        encoded.put(0L, capacity);
        encoded.put(1L, (int) n);
        encoded.put(2L, Float.floatToIntBits(threshold));
        encoded.put(3L, 0);
        for (long i = 4; i < 4L + capacity; i++)
            encoded.put(i, 0);
        return encoded;
    }

    private static CompressedDataBuffer thresholdBuffer(IntPointer encoded, int capacity, long n, String algorithm) {
        CompressionDescriptor descriptor = new CompressionDescriptor();
        descriptor.setCompressedLength((4L + capacity) * 4L);
        descriptor.setOriginalLength(n * 4L);
        descriptor.setOriginalElementSize(4);
        descriptor.setNumberOfElements(n);
        descriptor.setCompressionAlgorithm(algorithm);
        descriptor.setCompressionType(CompressionType.LOSSLESS);
        return new CompressedDataBuffer(encoded, descriptor);
    }

    private static int[] sortedEntries(IntPointer encoded) {
        int count = encoded.get(0L);
        int[] entries = new int[count];
        for (int i = 0; i < count; i++)
            entries[i] = encoded.get(4L + i);
        Arrays.sort(entries);
        return entries;
    }

    // ---------------------------------------------------------------------------------------------
    // Element conversions
    // ---------------------------------------------------------------------------------------------

    /**
     * Old behaviour: FLOAT(6) was decoded as sd::DOUBLE, so FLOAT->FLOAT16 read the float buffer as
     * doubles (garbage, reading past the source), and FLOAT16->FLOAT wrote 8-byte doubles into the
     * 4-byte target (wrong values / out-of-bounds write). On CUDA the host loop dereferenced device
     * pointers.
     */
    @Test
    @DisplayName("FLOAT -> FLOAT16 -> FLOAT round trip keeps the half-precision values")
    public void floatHalfRoundTrip() {
        INDArray source = Nd4j.createFromArray(0.0f, 1.0f, -1.0f, 0.5f, 2.25f, -1024.0f, 65504.0f, 0.1f, 3.14159f, -7.75f);

        INDArray half = convert(source, DataTypeEx.FLOAT, DataTypeEx.FLOAT16, DataType.HALF);
        assertArrayEquals(asFloats(source.castTo(DataType.HALF)), asFloats(half), 0.0f);

        INDArray back = convert(half, DataTypeEx.FLOAT16, DataTypeEx.FLOAT, DataType.FLOAT);
        assertArrayEquals(asFloats(half), back.toFloatVector(), 0.0f);
        // values exactly representable in half survive unchanged
        float[] roundTripped = back.toFloatVector();
        assertEquals(2.25f, roundTripped[4], 0.0f);
        assertEquals(-1024.0f, roundTripped[5], 0.0f);
        assertEquals(65504.0f, roundTripped[6], 0.0f);
    }

    /**
     * Large enough (300k elements) that the CUDA launch has to grid-stride: the device kernel grid
     * is capped below N. Old behaviour: same FLOAT-as-DOUBLE decode as above.
     */
    @Test
    @DisplayName("FLOAT -> FLOAT16 on a buffer larger than one launch grid")
    public void floatToHalfLargeBuffer() {
        INDArray source = Nd4j.rand(DataType.FLOAT, 300_017).subi(0.5).muli(200.0);
        INDArray half = convert(source, DataTypeEx.FLOAT, DataTypeEx.FLOAT16, DataType.HALF);
        assertArrayEquals(asFloats(source.castTo(DataType.HALF)), asFloats(half), 0.0f);
    }

    /**
     * Old behaviour: FLOAT(6) -> DOUBLE(7) ran as sd DOUBLE -> sd INT8, producing truncated bytes,
     * and the host path widened through float.
     */
    @Test
    @DisplayName("FLOAT -> DOUBLE is exact and DOUBLE -> DOUBLE keeps double precision")
    public void floatToDoubleExact() {
        INDArray source = Nd4j.createFromArray(0.1f, -1e-7f, 3.4e38f, 123456.789f, -0.0f, 1.0f);
        INDArray dbl = convert(source, DataTypeEx.FLOAT, DataTypeEx.DOUBLE, DataType.DOUBLE);
        double[] expected = source.castTo(DataType.DOUBLE).toDoubleVector();
        assertArrayEquals(expected, dbl.toDoubleVector(), 0.0);

        INDArray narrow = convert(dbl, DataTypeEx.DOUBLE, DataTypeEx.FLOAT, DataType.FLOAT);
        assertArrayEquals(source.toFloatVector(), narrow.toFloatVector(), 0.0f);

        // a same-type copy must not round through float: 0.1 and 1/3 are not floats
        INDArray precise = Nd4j.createFromArray(0.1, 1.0 / 3.0, Math.PI, -1e-300);
        INDArray copy = convert(precise, DataTypeEx.DOUBLE, DataTypeEx.DOUBLE, DataType.DOUBLE);
        assertArrayEquals(precise.toDoubleVector(), copy.toDoubleVector(), 0.0);
    }

    /**
     * Old behaviour: INT8(1) was decoded as BOOL and UINT8(2) as FLOAT8, so FLOAT -> INT8 produced
     * 0/1 values and UINT8 conversions were FP8 conversions (or no-ops).
     */
    @Test
    @DisplayName("INT8 and UINT8 conversions keep sign and range")
    public void int8AndUint8() {
        INDArray signed = Nd4j.createFromArray(-128.0f, -5.0f, 0.0f, 3.0f, 127.0f);
        INDArray int8 = convert(signed, DataTypeEx.FLOAT, DataTypeEx.INT8, DataType.BYTE);
        assertArrayEquals(new float[]{-128f, -5f, 0f, 3f, 127f}, asFloats(int8), 0.0f);
        INDArray int8Back = convert(int8, DataTypeEx.INT8, DataTypeEx.FLOAT, DataType.FLOAT);
        assertArrayEquals(signed.toFloatVector(), int8Back.toFloatVector(), 0.0f);

        INDArray unsigned = Nd4j.createFromArray(0.0f, 5.0f, 128.0f, 200.0f, 255.0f);
        INDArray uint8 = convert(unsigned, DataTypeEx.FLOAT, DataTypeEx.UINT8, DataType.UBYTE);
        INDArray uint8Back = convert(uint8, DataTypeEx.UINT8, DataTypeEx.FLOAT, DataType.FLOAT);
        // 200 must stay 200, not wrap to -56
        assertArrayEquals(unsigned.toFloatVector(), uint8Back.toFloatVector(), 0.0f);

        // byte <-> byte across signedness for the shared range
        INDArray shared = Nd4j.createFromArray(0.0f, 1.0f, 64.0f, 127.0f);
        INDArray asInt8 = convert(shared, DataTypeEx.FLOAT, DataTypeEx.INT8, DataType.BYTE);
        INDArray asUint8 = convert(asInt8, DataTypeEx.INT8, DataTypeEx.UINT8, DataType.UBYTE);
        INDArray sharedBack = convert(asUint8, DataTypeEx.UINT8, DataTypeEx.DOUBLE, DataType.DOUBLE);
        assertArrayEquals(new double[]{0, 1, 64, 127}, sharedBack.toDoubleVector(), 0.0);
    }

    /**
     * Old behaviour: INT16(4) was decoded as HALF2 (unsupported, printf only) and UINT16(5) as
     * FLOAT32, so neither produced 16-bit integers.
     */
    @Test
    @DisplayName("INT16 and UINT16 conversions round trip")
    public void int16AndUint16() {
        INDArray signed = Nd4j.createFromArray(-30000.0f, -1.0f, 0.0f, 12345.0f, 32767.0f);
        INDArray int16 = convert(signed, DataTypeEx.FLOAT, DataTypeEx.INT16, DataType.SHORT);
        INDArray int16Back = convert(int16, DataTypeEx.INT16, DataTypeEx.FLOAT, DataType.FLOAT);
        assertArrayEquals(signed.toFloatVector(), int16Back.toFloatVector(), 0.0f);

        INDArray unsigned = Nd4j.createFromArray(0.0f, 1.0f, 40000.0f, 65535.0f);
        INDArray uint16 = convert(unsigned, DataTypeEx.FLOAT, DataTypeEx.UINT16, DataType.UINT16);
        INDArray uint16Back = convert(uint16, DataTypeEx.UINT16, DataTypeEx.FLOAT, DataType.FLOAT);
        assertArrayEquals(unsigned.toFloatVector(), uint16Back.toFloatVector(), 0.0f);
    }

    /**
     * Values beyond the half range (|x| > 65504) must follow the framework's float16 conversion
     * (castTo(HALF) is the oracle), keep their sign, and 65504 itself must survive. Old behaviour:
     * FLOAT read as DOUBLE, so none of these values came out.
     */
    @Test
    @DisplayName("FLOAT -> FLOAT16 outside the half range matches castTo(HALF)")
    public void floatToHalfBounds() {
        INDArray source = Nd4j.createFromArray(65504.0f, -65504.0f, 65519.0f, 65520.0f, 70000.0f, -70000.0f,
                1e6f, -1e6f, Float.MAX_VALUE, -Float.MAX_VALUE, 6e-8f, 1e-9f, -1e-9f);
        INDArray half = convert(source, DataTypeEx.FLOAT, DataTypeEx.FLOAT16, DataType.HALF);
        float[] actual = asFloats(half);
        assertArrayEquals(asFloats(source.castTo(DataType.HALF)), actual, 0.0f);

        assertEquals(65504.0f, actual[0], 0.0f);
        assertEquals(-65504.0f, actual[1], 0.0f);
        float[] input = source.toFloatVector();
        for (int i = 2; i < 10; i++) {
            assertEquals(Math.signum(input[i]), Math.signum(actual[i]), 0.0f, "sign of element " + i);
            assertTrue(Math.abs(actual[i]) >= 65504.0f, "out-of-range element " + i + " shrank: " + actual[i]);
        }
    }

    /**
     * Old behaviour: THRESHOLD(8)/FTHRESHOLD(9) were decoded as plain sd::DataType ordinals (INT16 /
     * INT32), so a threshold-to-threshold pair silently ran as an element-wise int cast instead of
     * being rejected. Both sides being an encoded format is still genuinely undefined (there is no
     * "re-encode a threshold stream as a different encoding" operation), so this must keep throwing
     * even now that FLOAT8 and Vulkan THRESHOLD/FTHRESHOLD are supported.
     */
    @Test
    @DisplayName("Threshold-to-threshold pairs still fail loudly")
    public void unsupportedPairsThrow() {
        INDArray source = Nd4j.zeros(DataType.INT32, 12);
        INDArray target = Nd4j.zeros(DataType.INT32, 12);
        assertThrows(RuntimeException.class, () ->
                Nd4j.getNDArrayFactory().convertDataEx(DataTypeEx.THRESHOLD, source.data(), DataTypeEx.FTHRESHOLD, target.data()));
        assertThrows(RuntimeException.class, () ->
                Nd4j.getNDArrayFactory().convertDataEx(DataTypeEx.FTHRESHOLD, source.data(), DataTypeEx.THRESHOLD, target.data()));
    }

    // ---------------------------------------------------------------------------------------------
    // FLOAT8 (E4M3FN, sd::float8 -- see libnd4j types/float8.h)
    // ---------------------------------------------------------------------------------------------

    /**
     * Old behaviour: FLOAT8(0) was decoded as sd INHERIT, printed "Unsupported types conversion" and
     * returned success, leaving the target untouched; convertTypes also unconditionally threw
     * "FLOAT8 has no native conversion on any backend" before the native E4M3FN path existed.
     *
     * <p>E4M3FN: 1 sign, 4 exponent bits (bias=7), 3 mantissa bits, no Inf (NaN=0x7F/0xFF), range
     * ±448, round-to-nearest-even. Every expected value below is hand-derived from that format so the
     * assertions are exact, not an approximation of a second implementation:
     * <ul>
     *   <li>0, 1, 2, 448 and -448 fall exactly on the E4M3FN grid (zero rounding error).</li>
     *   <li>2^-9 (0.001953125) is the smallest-but-one subnormal and round-trips exactly.</li>
     *   <li>2^-10 (0.0009765625) is exactly half the subnormal step between 0 and 2^-9; ties round to
     *       even, and 0 is the even neighbour, so it rounds down to 0.</li>
     *   <li>1.0625 is exactly halfway between the grid points 1.0 and 1.125 (step 1/8 at this
     *       exponent); the current mantissa (0, even) wins the tie, rounding down to 1.0.</li>
     *   <li>1.1875 is exactly halfway between 1.125 and 1.25; the current mantissa (1, odd) loses the
     *       tie, rounding up to 1.25.</li>
     *   <li>500 and -500 exceed the ±448 max magnitude and saturate (clamp) rather than overflow.</li>
     * </ul>
     */
    @Test
    @DisplayName("FLOAT -> FLOAT8 -> FLOAT: round-to-nearest-even, subnormal, and saturation")
    public void float8RoundingSubnormalAndSaturation() {
        float[] input = {
                0.0f, 1.0f, -1.0f, 2.0f, -2.0f,
                448.0f, -448.0f, 500.0f, -500.0f,
                0.001953125f, 0.0009765625f,
                1.0625f, 1.1875f,
        };
        float[] expected = {
                0.0f, 1.0f, -1.0f, 2.0f, -2.0f,
                448.0f, -448.0f, 448.0f, -448.0f,
                0.001953125f, 0.0f,
                1.0f, 1.25f,
        };

        INDArray source = Nd4j.createFromArray(input);
        INDArray fp8 = convert(source, DataTypeEx.FLOAT, DataTypeEx.FLOAT8, DataType.FLOAT8);
        INDArray back = convert(fp8, DataTypeEx.FLOAT8, DataTypeEx.FLOAT, DataType.FLOAT);
        assertArrayEquals(expected, back.toFloatVector(), 0.0f);

        // FLOAT8 -> FLOAT8 is a copy (never re-rounds an already-quantized value).
        INDArray copy = convert(fp8, DataTypeEx.FLOAT8, DataTypeEx.FLOAT8, DataType.FLOAT8);
        assertArrayEquals(expected, asFloats(copy), 0.0f);
    }

    /** E4M3FN has no infinity: both NaN and +/-Inf inputs collapse to the same NaN encoding. */
    @Test
    @DisplayName("FLOAT -> FLOAT8: NaN and infinities become NaN (E4M3FN has no Inf)")
    public void float8NaNAndInfinity() {
        INDArray source = Nd4j.createFromArray(Float.NaN, Float.POSITIVE_INFINITY, Float.NEGATIVE_INFINITY, 1.0f);
        INDArray fp8 = convert(source, DataTypeEx.FLOAT, DataTypeEx.FLOAT8, DataType.FLOAT8);
        INDArray back = convert(fp8, DataTypeEx.FLOAT8, DataTypeEx.FLOAT, DataType.FLOAT);
        float[] actual = back.toFloatVector();
        assertTrue(Float.isNaN(actual[0]), "NaN input");
        assertTrue(Float.isNaN(actual[1]), "+Inf input (no Inf in E4M3FN)");
        assertTrue(Float.isNaN(actual[2]), "-Inf input (no Inf in E4M3FN)");
        assertEquals(1.0f, actual[3], 0.0f, "ordinary value alongside the special inputs");
    }

    /**
     * FLOAT8 must interoperate with every other DataTypeEx element type, not just FLOAT. Integers in
     * [-15, 15] sit on the E4M3FN grid at unit spacing (granularity only widens to 2 at magnitude 16),
     * so every value below round-trips through FLOAT8 with zero rounding error regardless of which
     * type it started and ended as.
     */
    @Test
    @DisplayName("FLOAT8 round-trips exactly through every other DataTypeEx element type")
    public void float8InteroperatesWithEveryNumericType() {
        assertFloat8RoundTrip(DataTypeEx.INT8, DataType.BYTE, -15.0f, -8.0f, -1.0f, 0.0f, 1.0f, 8.0f, 15.0f);
        assertFloat8RoundTrip(DataTypeEx.UINT8, DataType.UBYTE, 0.0f, 1.0f, 8.0f, 15.0f);
        assertFloat8RoundTrip(DataTypeEx.FLOAT16, DataType.HALF, -15.0f, -8.0f, -1.0f, 0.0f, 1.0f, 8.0f, 15.0f);
        assertFloat8RoundTrip(DataTypeEx.INT16, DataType.SHORT, -15.0f, -8.0f, -1.0f, 0.0f, 1.0f, 8.0f, 15.0f);
        assertFloat8RoundTrip(DataTypeEx.UINT16, DataType.UINT16, 0.0f, 1.0f, 8.0f, 15.0f);
        assertFloat8RoundTrip(DataTypeEx.DOUBLE, DataType.DOUBLE, -15.0f, -8.0f, -1.0f, 0.0f, 1.0f, 8.0f, 15.0f);
    }

    private static void assertFloat8RoundTrip(DataTypeEx otherEx, DataType otherType, float... values) {
        INDArray source = Nd4j.createFromArray(values).castTo(otherType);
        INDArray fp8 = convert(source, otherEx, DataTypeEx.FLOAT8, DataType.FLOAT8);
        INDArray back = convert(fp8, DataTypeEx.FLOAT8, otherEx, otherType);
        assertArrayEquals(values, asFloats(back), 0.0f, "round trip through FLOAT8 for " + otherEx);
    }

    // ---------------------------------------------------------------------------------------------
    // THRESHOLD / FTHRESHOLD encodings
    // ---------------------------------------------------------------------------------------------

    private static final float[] THRESHOLD_INPUT = {0.0f, 0.7f, -0.2f, -1.5f, 0.3f, 2.0f, -0.6f, 0.05f};

    /**
     * Encode through a CompressedDataBuffer target and decode through a CompressedDataBuffer source
     * (on CUDA: device encode and device decode on the caller's stream). Old behaviour: THRESHOLD(8)
     * was decoded as sd INT16, so "encoding" was an element-wise cast of misread floats and decoding
     * never accumulated anything.
     */
    @Test
    @DisplayName("THRESHOLD encode/decode round trip with residual")
    public void thresholdRoundTrip() {
        long n = THRESHOLD_INPUT.length;
        int capacity = 4; // |x| >= 0.5: 0.7, -1.5, 2.0, -0.6
        IntPointer encoded = thresholdHeader(capacity, n, 0.5f);
        CompressedDataBuffer compressed = thresholdBuffer(encoded, capacity, n, "THRESHOLD");

        INDArray source = Nd4j.createFromArray(THRESHOLD_INPUT);
        placeOnDevice(source);

        Nd4j.getNDArrayFactory().convertDataEx(DataTypeEx.FLOAT, source.data(), DataTypeEx.THRESHOLD, compressed);

        assertEquals(4, encoded.get(0L), "encoded entry count");
        assertEquals((int) n, encoded.get(1L), "encoded length");
        assertEquals(0.5f, Float.intBitsToFloat(encoded.get(2L)), 0.0f, "encoded threshold");
        assertArrayEquals(new int[]{-7, -4, 2, 6}, sortedEntries(encoded), "1-based signed indices");
        // the encoded part is subtracted from the source (residual)
        assertArrayEquals(new float[]{0.0f, 0.2f, -0.2f, -1.0f, 0.3f, 1.5f, -0.1f, 0.05f},
                source.toFloatVector(), 1e-6f);

        INDArray decoded = Nd4j.zeros(DataType.FLOAT, n);
        placeOnDevice(decoded);
        Nd4j.getNDArrayFactory().convertDataEx(DataTypeEx.THRESHOLD, compressed, DataTypeEx.FLOAT, decoded.data());
        assertArrayEquals(new float[]{0f, 0.5f, 0f, -0.5f, 0f, 0.5f, -0.5f, 0f}, decoded.toFloatVector(), 0.0f);

        // decoding accumulates into the target and also works into DOUBLE
        INDArray accumulated = Nd4j.valueArrayOf(new long[]{n}, 1.0, DataType.DOUBLE);
        placeOnDevice(accumulated);
        Nd4j.getNDArrayFactory().convertDataEx(DataTypeEx.THRESHOLD, compressed, DataTypeEx.DOUBLE, accumulated.data());
        assertArrayEquals(new double[]{1, 1.5, 1, 0.5, 1, 1.5, 0.5, 1}, accumulated.toDoubleVector(), 0.0);

        // the decompress-to-new-buffer path allocates a zeroed buffer of the requested type
        DataBuffer fresh = Nd4j.getNDArrayFactory().convertDataEx(DataTypeEx.THRESHOLD, compressed, DataTypeEx.DOUBLE);
        assertEquals(DataType.DOUBLE, fresh.dataType());
        assertArrayEquals(new double[]{0, 0.5, 0, -0.5, 0, 0.5, -0.5, 0},
                Nd4j.create(fresh, n).toDoubleVector(), 0.0);
    }

    /**
     * The encoder must publish the number of entries it actually wrote, not the caller's capacity.
     * Host pointers on every backend (the CudaThreshold compress path). Old behaviour: no encoding at
     * all; before the regression the count stayed at the capacity, so decoders read unwritten slots.
     */
    @Test
    @DisplayName("THRESHOLD encode reports the written count, not the capacity")
    public void thresholdEncodeReportsWrittenCount() {
        long n = THRESHOLD_INPUT.length;
        int capacity = 7; // only 4 elements qualify
        IntPointer encoded = thresholdHeader(capacity, n, 0.5f);

        INDArray source = Nd4j.createFromArray(THRESHOLD_INPUT);
        Nd4j.getAffinityManager().ensureLocation(source, AffinityManager.Location.HOST);
        Nd4j.getNDArrayFactory().convertDataEx(DataTypeEx.FLOAT, source.data().addressPointer(),
                DataTypeEx.THRESHOLD, encoded, n);
        Nd4j.getAffinityManager().tagLocation(source, AffinityManager.Location.HOST);

        assertEquals(4, encoded.get(0L));
        assertArrayEquals(new int[]{-7, -4, 2, 6}, sortedEntries(encoded));
    }

    /**
     * FTHRESHOLD carries a ratio; the effective threshold is max|x| - max|x| * ratio. With ratio 0.5
     * and max|x| = 2.0 only |x| >= 1.0 qualifies. Old behaviour: FTHRESHOLD(9) decoded as sd INT32
     * (no encoding); the partially restored code then used the ratio itself as the threshold (four
     * entries instead of two).
     */
    @Test
    @DisplayName("FTHRESHOLD derives the threshold from the max magnitude")
    public void flexibleThresholdRoundTrip() {
        long n = THRESHOLD_INPUT.length;
        int capacity = 2;
        IntPointer encoded = thresholdHeader(capacity + 2, n, 0.5f);
        CompressedDataBuffer compressed = thresholdBuffer(encoded, capacity + 2, n, "FTHRESHOLD");

        INDArray source = Nd4j.createFromArray(THRESHOLD_INPUT);
        placeOnDevice(source);
        Nd4j.getNDArrayFactory().convertDataEx(DataTypeEx.FLOAT, source.data(), DataTypeEx.FTHRESHOLD, compressed);

        assertEquals(1.0f, Float.intBitsToFloat(encoded.get(2L)), 0.0f, "effective threshold");
        assertEquals(capacity, encoded.get(0L), "entries with |x| >= 1.0");
        assertArrayEquals(new int[]{-4, 6}, sortedEntries(encoded));

        INDArray decoded = Nd4j.zeros(DataType.FLOAT, n);
        placeOnDevice(decoded);
        Nd4j.getNDArrayFactory().convertDataEx(DataTypeEx.FTHRESHOLD, compressed, DataTypeEx.FLOAT, decoded.data());
        assertArrayEquals(new float[]{0f, 0f, 0f, -1f, 0f, 1f, 0f, 0f}, decoded.toFloatVector(), 0.0f);
    }

    // ---------------------------------------------------------------------------------------------
    // CUDA: device pointers on each device
    // ---------------------------------------------------------------------------------------------

    private static void convertOnDevice(int deviceId) throws Exception {
        assumeTrue(isCuda(), "device-pointer conversions are a CUDA backend case");
        int devices = Nd4j.getAffinityManager().getNumberOfDevices();
        assumeTrue(devices > deviceId, "needs CUDA device " + deviceId + " (have " + devices + ")");

        AtomicReference<Throwable> failure = new AtomicReference<>();
        Thread worker = new Thread(() -> {
            try {
                Nd4j.getAffinityManager().setDeviceForCurrentThread(deviceId);
                assertEquals(deviceId, Nd4j.getAffinityManager().getDeviceForCurrentThread().intValue());

                INDArray source = Nd4j.createFromArray(0.1f, -2.5f, 1024.0f, 65504.0f, 70000.0f, -0.0f, 3.0f);
                INDArray half = convert(source, DataTypeEx.FLOAT, DataTypeEx.FLOAT16, DataType.HALF);
                assertArrayEquals(asFloats(source.castTo(DataType.HALF)), asFloats(half), 0.0f);

                INDArray dbl = convert(half, DataTypeEx.FLOAT16, DataTypeEx.DOUBLE, DataType.DOUBLE);
                assertArrayEquals(half.castTo(DataType.DOUBLE).toDoubleVector(), dbl.toDoubleVector(), 0.0);

                INDArray bytes = convert(Nd4j.createFromArray(-3.0f, 0.0f, 100.0f), DataTypeEx.FLOAT,
                        DataTypeEx.INT8, DataType.BYTE);
                assertArrayEquals(new float[]{-3f, 0f, 100f}, asFloats(bytes), 0.0f);

                // device encode + device decode on this device's stream
                long n = THRESHOLD_INPUT.length;
                IntPointer encoded = thresholdHeader(4, n, 0.5f);
                CompressedDataBuffer compressed = thresholdBuffer(encoded, 4, n, "THRESHOLD");
                INDArray residual = Nd4j.createFromArray(THRESHOLD_INPUT);
                placeOnDevice(residual);
                Nd4j.getNDArrayFactory().convertDataEx(DataTypeEx.FLOAT, residual.data(), DataTypeEx.THRESHOLD, compressed);
                assertArrayEquals(new int[]{-7, -4, 2, 6}, sortedEntries(encoded));

                INDArray decoded = Nd4j.zeros(DataType.FLOAT, n);
                placeOnDevice(decoded);
                Nd4j.getNDArrayFactory().convertDataEx(DataTypeEx.THRESHOLD, compressed, DataTypeEx.FLOAT, decoded.data());
                assertArrayEquals(new float[]{0f, 0.5f, 0f, -0.5f, 0f, 0.5f, -0.5f, 0f}, decoded.toFloatVector(), 0.0f);
            } catch (Throwable t) {
                failure.set(t);
            }
        }, "convertDataEx-device-" + deviceId);
        worker.start();
        worker.join();
        if (failure.get() != null) {
            if (failure.get() instanceof Error)
                throw (Error) failure.get();
            throw new AssertionError("conversion on device " + deviceId + " failed", failure.get());
        }
    }

    /**
     * Old behaviour on CUDA: convertTypes ran host loops over device pointers (segfault / garbage).
     */
    @Test
    @DisplayName("CUDA device-pointer conversions on device 0")
    public void deviceConversionsOnDevice0() throws Exception {
        convertOnDevice(0);
    }

    /**
     * Same as device 0, on the second GPU (no peer access to device 0 assumed): staging buffers and
     * kernels must use the thread's device, not device 0.
     */
    @Test
    @DisplayName("CUDA device-pointer conversions on device 1")
    public void deviceConversionsOnDevice1() throws Exception {
        convertOnDevice(1);
    }
}
