/* ******************************************************************************
 * Copyright (c) Eclipse Deeplearning4j contributors.
 * This program and the accompanying materials are made available under the
 * terms of the Apache License, Version 2.0 which is available at
 * https://www.apache.org/licenses/LICENSE-2.0.
 * SPDX-License-Identifier: Apache-2.0
 ******************************************************************************/
package org.eclipse.deeplearning4j.nd4j.autodiff.samediff;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;
import org.junit.jupiter.params.provider.ValueSource;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.diagnostics.DspDiagnostics;
import org.nd4j.autodiff.samediff.internal.InferenceSession;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.api.ops.OpContext;
import org.nd4j.linalg.api.ops.contract.KernelSpecContract;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.indexing.NDArrayIndex;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.function.Supplier;
import java.util.stream.IntStream;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assertions.fail;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * Quantized block formats are bit layouts, so their decode and (Q4_0 / Q8_0) encode are compositions over the raw-bit
 * primitives every lane maps (INPUT_GATHER byte reads at computed offsets, BIT_AND / BIT_OR / BIT_XOR, SHL / SHR,
 * CONVERT, BITCAST, SELECT and the central FP8 rules), declared once in {@code BlockDecodeCompositions.cpp} from
 * {@code GgmlBlockDecodeTemplates.h}'s single decode and {@code GgmlCodebooks.h}'s single codebook set (ADR-0184). The
 * quantized-matmul family is that decode feeding the central GEMM. This class holds those rows to native:
 * <ul>
 *   <li>the lane-independent facts: no lane declines a row of the family as "declares no primitive program", the row
 *       facts derive a program for each, the block geometry this class generates data for is native's, and native's own
 *       Q4_0 / Q8_0 rounding is the one the body states (a CUDA artifact runs its own kernel there);</li>
 *   <li>every GGML format (0..22) decoded through every lane this artifact carries, at the FLOAT32 and HALF storages the
 *       decode narrows to (BFLOAT16 / DOUBLE and signed byte input on representative formats), bit for bit;</li>
 *   <li>fp8_dequantize at both FP8 formats and both output storages, over every one of the 256 code bytes;</li>
 *   <li>kv_cache_dequantize at INT8 / FP8_E4M3 / FP8_E5M2 / the compact INT4 layout (the byte row of
 *       {@code ceil(rowLen / 2)} bytes, odd row lengths included), over every code byte;</li>
 *   <li>quantize_q4_0 / quantize_q8_0 at every float input storage, over rounding ties, the first-largest rule, a zero
 *       block and negative zeros, and on inputs of rank 1 to 4: native takes the input as one flat buffer, so the 32-element
 *       blocks run over its C-order stream whatever its shape (blocks that span rows, extents that are not powers of
 *       two), which the row's {@code GATHERED_FLAT} placement presents and the dispatcher restates over the input's own
 *       axes;</li>
 *   <li>the ggml_qmatmul family on data whose every product and partial sum is exact (power-of-two block scales, small
 *       integer activations), so the central GEMM's accumulation order cannot differ from native's and the whole
 *       call, decode included, compares bit for bit;</li>
 *   <li>the ggml_qmatmul and ggml_qmatmul_lora forward rows again on random operands (both signs, magnitudes over
 *       several binades, block scales that are not powers of two), where the contraction's association shows
 *       (ADR-0184 decision 5). The reference lane is native's bits exactly (CPU helper): its CONTRACT folds one serial
 *       ascending K
 *       chain, as native's CPU helper does; on a CUDA artifact native's own kernel is the warp/block tree, so a
 *       chain-folding case there is RED until contractlanes-tree states it, never enveloped. A lane that expands the
 *       contraction the same way is held to native's bits through
 *       {@link KernelCatalogComparison#assertLaneMatchesNative}; a lane whose CONTRACT is a vendor primitive chooses
 *       its own K order and is held to {@link MatmulContractionBound}, never to a bound of the row's own.</li>
 *   <li>the operands native raises on: a packed buffer short of its blocks, a partial quantize block, and a
 *       quantized-matmul call whose format, K or packed length native REQUIREs otherwise are declined by the lane
 *       (the extent each row declares, {@code KernelSpec::operandExtent} / {@code RowGraph::operandExtent}), and native
 *       raises its own error, where the lane would have computed a result;</li>
 *   <li>a quantize input whose buffer native reads is not its C-order stream: native passes a FLOAT32 input itself,
 *       so an F-order array or a view whose rows are padded declines and native runs it as it always did; any other
 *       float storage is read as the copy {@code cast(FLOAT32)} makes, dense in the input's own order char, so a
 *       C-order view of it (padded rows, a strided vector) is taken bit for bit and an F-order one declines. Native's
 *       own reads are held to that table first (section 9), then each cell to the lane (the row's operand read,
 *       {@code KernelSpec::operandReads}).</li>
 * </ul>
 * A call a lane does not take runs the native op and carries no lane assertion (ADR-0168 section 8); a call the lane's
 * census cell takes must be emitted by it and match native exactly. The CPU lane is held to taking every row of the
 * family ({@link #theCpuLaneTakesEveryRowOfTheFamily}): the decode has to be provable on the nd4j-native artifact.
 */
class BlockDecodeKernelSpecLaneParityTest {
    // Every compiled lane. A lane that does not take a call skips it with its census cell's typed cause
    // (assumeLaneTakes); ONEDNN_GRAPH is a delegation lane, measured against the vendor ops it maps.
    private static final List<LaneUnderTest> LANES = Arrays.asList(LaneUnderTest.CPU_MLIR, LaneUnderTest.MLX,
            LaneUnderTest.OPENVINO, LaneUnderTest.TRITON, LaneUnderTest.VULKAN, LaneUnderTest.NVRTC,
            LaneUnderTest.PTX, LaneUnderTest.HEXAGON, LaneUnderTest.LEVEL_ZERO, LaneUnderTest.TPU,
            LaneUnderTest.ONEDNN_GRAPH);
    private static final DataType[] FLOATS = {DataType.FLOAT, DataType.DOUBLE, DataType.HALF, DataType.BFLOAT16};
    private static final List<String> FAMILY_ROWS = Arrays.asList("ggml_dequantize", "ggml_qmatmul",
            "ggml_qmatmul_bp", "ggml_qmatmul_lora", "ggml_qmatmul_lora_bp", "fp8_dequantize", "kv_cache_dequantize",
            "quantize_q4_0", "quantize_q8_0");

    // ---- geometry of the 23 formats (GgmlQuantType / ggml::blockElements / ggml::blockBytes) -------------------------

    private static final String[] FORMATS = {"Q4_0", "Q4_1", "Q5_0", "Q5_1", "Q8_0", "Q8_1", "Q2_K", "Q3_K", "Q4_K",
            "Q5_K", "Q6_K", "Q8_K", "IQ2_XXS", "IQ2_XS", "IQ3_XXS", "IQ1_S", "IQ4_NL", "IQ3_S", "IQ2_S", "IQ4_XS",
            "IQ1_M", "TQ1_0", "TQ2_0"};
    private static final int[] BLOCK_BYTES = {18, 20, 22, 24, 34, 36, 84, 110, 144, 176, 210, 292, 66, 74, 98, 50, 18,
            110, 82, 136, 56, 54, 66};

    private static int blockElements(int format) {
        return format <= 5 || format == 16 ? 32 : 256;
    }

    /** GgmlDequantOutputType: F32 = 0, F16 = 1, BF16 = 2, F64 = 3. */
    private static long outputCode(DataType output) {
        switch (output) {
            case FLOAT: return 0;
            case HALF: return 1;
            case BFLOAT16: return 2;
            case DOUBLE: return 3;
            default: throw new IllegalArgumentException("no GgmlDequantOutputType code for " + output);
        }
    }

    // ---- deterministic data -------------------------------------------------------------------------------------

    /** xorshift64*: bytes that do not depend on java.util.Random's algorithm. */
    private static final class Bytes {
        private long state;

        Bytes(long seed) {
            state = seed == 0 ? 0x9E3779B97F4A7C15L : seed;
        }

        int next() {
            state ^= state >>> 12;
            state ^= state << 25;
            state ^= state >>> 27;
            return (int) ((state * 0x2545F4914F6CDD1DL) >>> 56) & 255;
        }
    }

    // Finite binary16 scales, written over the random block bytes: zeros of both signs, the smallest and largest
    // subnormals of both signs, one and minus one, and a value with a full mantissa. Every pattern is below 2.
    private static final int[] HALF_ANY_FINITE = {0x0000, 0x8000, 0x0001, 0x8001, 0x03FF, 0x3C00, 0xBC00, 0x3555};
    // 2^-6, 2^-5, 2^-4: scales whose products with the block's small integers stay exact in FLOAT32.
    private static final int[] HALF_POWER_OF_TWO = {0x2400, 0x2800, 0x2C00};
    private static final int[] FLOAT_ANY_FINITE = {0x00000000, 0x80000000, 0x00000001, 0x80000001, 0x007FFFFF,
            0x3F800000, 0xBF800000, 0x3E99999A};

    /**
     * Byte offsets inside one block of the little-endian binary16 scales a format's decode reads (the
     * {@code half(at)} calls of ggml::decode). Q8_K's scale is a binary32 at offset 0 and IQ1_M's is packed into the
     * high nibbles of its four 16-bit scale words, so both are placed separately.
     */
    private static int[] halfScaleOffsets(int format) {
        switch (format) {
            case 0: case 2: case 4: case 12: case 13: case 14: case 15: case 16: case 17: case 18: case 19:
                return new int[] {0};
            case 1: case 3: case 5: case 8: case 9:
                return new int[] {0, 2};
            case 6: return new int[] {80, 82};
            case 7: return new int[] {108};
            case 10: return new int[] {208};
            case 21: return new int[] {52};
            case 22: return new int[] {64};
            default: return new int[0];
        }
    }

    private static void put16(int[] data, int at, int bits) {
        data[at] = bits & 255;
        data[at + 1] = (bits >> 8) & 255;
    }

    private static void put32(int[] data, int at, int bits) {
        for (int i = 0; i < 4; ++i) data[at + i] = (bits >>> (8 * i)) & 255;
    }

    /**
     * {@code numBlocks} packed blocks of {@code format} as unsigned byte values. Random bytes, except that bit 6 of
     * every odd-offset byte is cleared (every scale field of every format is 2-byte aligned, so its high byte is at an
     * odd offset, and a clear bit 6 keeps a binary16 exponent below all-ones and a binary32 below 2.0: no infinity or
     * NaN scale), and the scale fields are then overwritten with the deterministic patterns above (any finite value,
     * or powers of two only when {@code powerOfTwoScales} asks for exact arithmetic).
     */
    private static int[] blockInts(int format, int numBlocks, long seed, boolean powerOfTwoScales) {
        final int blockBytes = BLOCK_BYTES[format];
        final int[] data = new int[numBlocks * blockBytes];
        final Bytes random = new Bytes(seed);
        for (int i = 0; i < data.length; ++i) {
            int value = random.next();
            if ((i & 1) == 1) value &= ~0x40;
            data[i] = value;
        }
        final int[] halfPatterns = powerOfTwoScales ? HALF_POWER_OF_TWO : HALF_ANY_FINITE;
        final int[] halfOffsets = halfScaleOffsets(format);
        for (int block = 0; block < numBlocks; ++block) {
            final int base = block * blockBytes;
            for (int field = 0; field < halfOffsets.length; ++field)
                put16(data, base + halfOffsets[field], halfPatterns[(block + 3 * field) % halfPatterns.length]);
            if (format == 11)
                put32(data, base, powerOfTwoScales ? 0x3D800000 : FLOAT_ANY_FINITE[block % FLOAT_ANY_FINITE.length]);
            if (format == 20) {
                // IQ1_M: d's four nibbles are the high nibbles of bytes 49, 51, 53 and 55 (low nibble first).
                final int bits = halfPatterns[block % halfPatterns.length];
                for (int nibble = 0; nibble < 4; ++nibble) {
                    final int at = base + 49 + 2 * nibble;
                    data[at] = (data[at] & 0x0F) | (((bits >> (4 * nibble)) & 15) << 4);
                }
            }
        }
        return data;
    }

    /** The unsigned byte values as an array of {@code storage} (UINT8, or INT8 holding the same eight bits). */
    private static INDArray bytes(int[] unsigned, DataType storage) {
        final int[] values = unsigned.clone();
        if (storage == DataType.INT8)
            for (int i = 0; i < values.length; ++i) values[i] = (byte) values[i];
        return Nd4j.createFromArray(values).castTo(storage);
    }

    private static float[] toFloats(double[] values) {
        final float[] result = new float[values.length];
        for (int i = 0; i < values.length; ++i) result[i] = (float) values[i];
        return result;
    }

    /** {@code rows x cols} FLOAT32 of -1, 0 and 1: every product and partial sum with the block scales is exact. */
    private static INDArray ternary(int rows, int cols, long seed) {
        final Bytes random = new Bytes(seed);
        final float[] values = new float[rows * cols];
        for (int i = 0; i < values.length; ++i) values[i] = (random.next() % 3) - 1;
        return Nd4j.createFromArray(values).reshape(rows, cols);
    }

    // ---- native reference and the lane run ---------------------------------------------------------------------

    /** The op run natively with the platform helpers off (the generic implementation the rows' programs reproduce). */
    private static INDArray[] nativeOutputs(String row, INDArray[] inputs, long[] iArgs, double[] tArgs) {
        final boolean previousHelpers = Nd4j.getEnvironment().helpersAllowed();
        Nd4j.getEnvironment().allowHelpers(false);
        try {
            final DynamicCustomOp op = DynamicCustomOp.builder(row).addInputs(inputs).build();
            if (tArgs.length > 0) op.addTArgument(tArgs);
            if (iArgs.length > 0) op.addIArgument(iArgs);
            final INDArray[] outputs = Nd4j.exec(op);
            final INDArray[] copies = new INDArray[outputs.length];
            for (int i = 0; i < outputs.length; ++i) copies[i] = outputs[i].dup();
            return copies;
        } finally {
            Nd4j.getEnvironment().allowHelpers(previousHelpers);
        }
    }

    private static void assumeLaneTakes(LaneUnderTest lane, String row, DataType dtype) {
        assumeLaneTakes(lane, row, dtype, dtype);
    }

    private static void assumeLaneTakes(LaneUnderTest lane, String row, DataType dtype, DataType target) {
        lane.requireRunnable();
        final boolean takes = KernelSpecContract.coverageKeyed(row) ? lane.takes(row, dtype, target)
                : lane.takes(row, dtype);
        assumeTrue(takes, lane + " does not take " + row + " at " + dtype
                + (KernelSpecContract.coverageKeyed(row) ? "->" + target : "")
                + ": " + lane.callCause(row, dtype, target));
    }

    /**
     * Runs {@code row} natively and through {@code lane} as a single-op DSP graph over placeholder operands, and
     * compares every output bit for bit ({@link KernelCatalogComparison#assertBitExact}: a NaN equals a NaN, a signed
     * zero differs from its opposite). The lane must have compiled the op (the census cell of the row at the sample
     * call is CENTRAL_TYPED_ADMISSION, so a decline of this call is a defect named by {@code selectForPlan}).
     */
    private static void assertLaneMatchesNative(LaneUnderTest lane, String row, INDArray[] inputs, long[] iArgs,
                                                double[] tArgs, String context) {
        assertLaneMatchesNative(lane, row, inputs, iArgs, tArgs, context, KernelCatalogComparison::assertBitExact);
    }

    /** How one output a lane produced is held to the same output native produced. */
    @FunctionalInterface
    private interface OutputComparison {
        void assertMatches(String context, INDArray expected, INDArray actual);
    }

    /**
     * {@link #assertLaneMatchesNative(LaneUnderTest, String, INDArray[], long[], double[], String)} with the comparison
     * of each output left to {@code comparison}: bit for bit above, and the lane-aware rule of section 7b where the
     * operands make the contraction's association show.
     */
    private static void assertLaneMatchesNative(LaneUnderTest lane, String row, INDArray[] inputs, long[] iArgs,
                                                double[] tArgs, String context, OutputComparison comparison) {
        final INDArray[] expected = nativeOutputs(row, inputs, iArgs, tArgs);
        final List<DataType> outputTypes = new ArrayList<>();
        for (INDArray output : expected) outputTypes.add(output.dataType());

        final boolean previousDsp = InferenceSession.isDynamicShapePlanEnabled();
        final int previousLevel = Nd4j.getNativeOps().dspDiagGetLevel();
        final Runnable restoreEnvironment = lane.applyEnvironment();
        try (SameDiff sd = SameDiff.create(); DspDiagnostics.Scope diagnostics = DspDiagnostics.scope(
                DspDiagnostics.COMPILE | DspDiagnostics.BACKEND | DspDiagnostics.JIT | DspDiagnostics.FALLBACK
                        | DspDiagnostics.FUSION | DspDiagnostics.GRAPH_REPLAY)) {
            InferenceSession.setDynamicShapePlanEnabled(true);
            DspDiagnostics.clear();
            DspDiagnostics.setLevel(Math.max(previousLevel, DspDiagnostics.LEVEL_DETAILED));
            final SDVariable[] variables = new SDVariable[inputs.length];
            final Map<String, INDArray> feeds = new LinkedHashMap<>();
            for (int i = 0; i < inputs.length; i++) {
                variables[i] = sd.placeHolder("in" + i, inputs[i].dataType(), inputs[i].shape());
                feeds.put(variables[i].name(), inputs[i]);
            }
            final DynamicCustomOp graphOp = new DynamicCustomOp(row, sd, variables, false) {
                @Override
                public List<DataType> calculateOutputDataTypes(List<DataType> inputTypes) {
                    return outputTypes;
                }

                @Override
                public int getNumOutputs() {
                    return outputTypes.size();
                }
            };
            if (tArgs.length > 0) graphOp.addTArgument(tArgs);
            if (iArgs.length > 0) graphOp.addIArgument(iArgs);
            final SDVariable[] outputs = graphOp.outputVariables();
            final String[] names = new String[outputs.length];
            for (int i = 0; i < outputs.length; ++i) names[i] = outputs[i].name();
            sd.setGraphExecutionMode(lane.mode);
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);

            final Supplier<Map<String, INDArray>> run = () -> {
                final Map<String, INDArray> produced = sd.output(feeds, names);
                final Map<String, INDArray> copies = new LinkedHashMap<>();
                for (String name : names) copies.put(name, produced.get(name).dup());
                return copies;
            };
            final Map<String, INDArray> actual = lane.executeInLane(sd, run, context);
            for (int i = 0; i < names.length; ++i)
                comparison.assertMatches(context + " output " + i, expected[i], actual.get(names[i]));
            lane.assertEmittedInLane(sd.dsp(), row, DspDiagnostics.getJsonReport(), context);
        } finally {
            restoreEnvironment.run();
            InferenceSession.setDynamicShapePlanEnabled(previousDsp);
        }
    }

    // ---- 1. lane-independent facts ----------------------------------------------------------------------------

    static Stream<Arguments> familyCellsAtFloatStorages() {
        final List<Arguments> cases = new ArrayList<>();
        for (String row : FAMILY_ROWS)
            for (DataType dtype : FLOATS) cases.add(Arguments.of(row, dtype));
        return cases.stream();
    }

    /** The rows used to decline everywhere with the central dispatcher's "declares no primitive program". */
    @ParameterizedTest(name = "{0}/{1}")
    @MethodSource("familyCellsAtFloatStorages")
    void noLaneDeclinesTheRowAsHavingNoProgram(String row, DataType dtype) {
        int cells = 0;
        for (LaneUnderTest lane : LaneUnderTest.values()) {
            if (lane.coverageEngineName == null) continue;
            final KernelSpecContract.CoverageCell cell = KernelSpecContract.coverageKeyed(row)
                    ? KernelSpecContract.coverage(row, lane.coverageEngineName, dtype, dtype)
                    : KernelSpecContract.coverage(row, lane.coverageEngineName, dtype);
            if (cell == null) continue;
            cells++;
            final String text = cell.getCause() + ' ' + cell.getDetail();
            assertFalse(text.contains("declares no primitive program"),
                    lane + "/" + row + "/" + dtype + " still declines for want of a program: " + text);
        }
        assumeTrue(cells > 0, "this artifact's census carries no cell of " + row + "/" + dtype);
    }

    @ParameterizedTest(name = "{0}")
    @ValueSource(strings = {"ggml_dequantize", "ggml_qmatmul", "ggml_qmatmul_bp", "ggml_qmatmul_lora",
            "ggml_qmatmul_lora_bp", "fp8_dequantize", "kv_cache_dequantize", "quantize_q4_0", "quantize_q8_0"})
    void rowFactsDeriveAProgram(String row) {
        final String report = Nd4j.getNativeOps().kernelSpecPrimitiveDeclarationReport();
        assertTrue(report != null && !report.isEmpty(), "kernelSpecPrimitiveDeclarationReport() returned nothing");
        final String lines = "\n" + report;
        final int underived = lines.indexOf("\nROWUNDERIVED " + row + " ");
        if (underived >= 0) {
            final int end = lines.indexOf('\n', underived + 1);
            fail(row + " still has no derived program: "
                    + lines.substring(underived + 1, end < 0 ? lines.length() : end));
        }
        assertTrue(lines.contains("\nROWFACT " + row + " "), row + " carries no ROWFACT line");
    }

    static Stream<Arguments> formatsWithNames() {
        return IntStream.range(0, FORMATS.length).mapToObj(format -> Arguments.of(format, FORMATS[format]));
    }

    /**
     * The block sizes this class generates data for are native's: exactly {@code blocks * blockBytes} bytes decode
     * {@code blocks * blockElements} elements, and one byte fewer is a truncated block buffer.
     */
    @ParameterizedTest(name = "{1}")
    @MethodSource("formatsWithNames")
    void blockGeometryMatchesTheNativeDequantizer(int format, String name) {
        final int blocks = 3;
        final long[] iArgs = {format, 0, (long) blocks * blockElements(format)};
        final long exactBytes = (long) blocks * BLOCK_BYTES[format];
        final INDArray exact = Nd4j.create(DataType.UINT8, exactBytes);
        assertEquals(blocks * blockElements(format),
                nativeOutputs("ggml_dequantize", new INDArray[] {exact}, iArgs, new double[0])[0].length(),
                name + ": the exact byte count decodes");
        final INDArray truncated = Nd4j.create(DataType.UINT8, exactBytes - 1);
        final RuntimeException raised = assertThrows(RuntimeException.class,
                () -> nativeOutputs("ggml_dequantize", new INDArray[] {truncated}, iArgs, new double[0]),
                name + ": one byte short of " + blocks + " blocks is a truncated block buffer");
        assertTrue(messageChain(raised).contains("ggml_dequantize: truncated packed block buffer"),
                name + ": native raised something other than its truncated-block text: " + messageChain(raised));
    }

    private static int[] nativeQuantizedBytes(String row, float[] block) {
        return nativeQuantizedBytes(row, Nd4j.createFromArray(block));
    }

    /** The bytes native writes for {@code input}, whatever its storage and layout. */
    private static int[] nativeQuantizedBytes(String row, INDArray input) {
        return nativeOutputs(row, new INDArray[] {input}, new long[0], new double[0])[0].castTo(DataType.INT32)
                .toIntVector();
    }

    /**
     * Q8_0 is {@code lround(x * id)}: half-way cases round away from zero (0.5 -> 1, 2.5 -> 3), not to even. The
     * block holds amax 127 (d = 1, id = 1), so each half-integer is a tie. The scale 1.0 is the binary16 pattern
     * 0x3C00. On a CUDA artifact this runs the CUDA kernel.
     */
    @Test
    void nativeQuantizeQ8_0RoundsHalfWayCasesAwayFromZero() {
        final float[] block = new float[32];
        final float[] head = {127f, 0.5f, 1.5f, 2.5f, 3.5f, -0.5f, -1.5f, -2.5f, -3.5f};
        System.arraycopy(head, 0, block, 0, head.length);
        final int[] expected = new int[34];
        final int[] prefix = {0x00, 0x3C, 127, 1, 2, 3, 4, 255, 254, 253, 252};
        System.arraycopy(prefix, 0, expected, 0, prefix.length);
        assertArrayEquals(expected, nativeQuantizedBytes("quantize_q8_0", block));
    }

    /**
     * Q4_0 is {@code clamp(trunc(x * id + 8.5), 0, 15)} with d = max / -8, max the signed value of the FIRST element of
     * largest magnitude (a later +8 does not replace the leading -8): d = 1, id = 1. 2.25 -> 10.75 -> 10 (truncated,
     * not rounded); 7 -> 15.5 -> 15; -8 -> 0.5 -> 0.
     */
    @Test
    void nativeQuantizeQ4_0TruncatesAndKeepsTheFirstLargest() {
        final float[] block = new float[32];
        final float[] head = {-8f, 7f, 0f, -0.5f, 1.5f, 2.25f, -1f, -7.5f};
        System.arraycopy(head, 0, block, 0, head.length);
        block[20] = 8f;
        final int[] expected = new int[18];
        Arrays.fill(expected, 0x88);
        expected[0] = 0x00;
        expected[1] = 0x3C;
        // Split-half GGML Q4_0 packing: qs[j] holds element j in the low nibble and element j + 16 in the high nibble.
        // Elements 0..7 -> nibbles {0, 15, 8, 8, 10, 10, 7, 1}; elements 16..31 are 0 (nibble 8) except element 20 (+8 -> 15).
        expected[2 + 0] = 0x80;
        expected[2 + 1] = 0x8F;
        expected[2 + 4] = 0xFA;
        expected[2 + 5] = 0x8A;
        expected[2 + 6] = 0x87;
        expected[2 + 7] = 0x81;
        assertArrayEquals(expected, nativeQuantizedBytes("quantize_q4_0", block));
    }

    // ---- 2. the CPU lane takes the family ------------------------------------------------------------------------

    static Stream<Arguments> cpuLaneCells() {
        final List<Arguments> cases = new ArrayList<>();
        for (DataType dtype : FLOATS) {
            cases.add(Arguments.of("ggml_dequantize", dtype));
            cases.add(Arguments.of("quantize_q4_0", dtype));
            cases.add(Arguments.of("quantize_q8_0", dtype));
        }
        for (String row : Arrays.asList("fp8_dequantize", "kv_cache_dequantize", "ggml_qmatmul", "ggml_qmatmul_bp",
                "ggml_qmatmul_lora", "ggml_qmatmul_lora_bp"))
            cases.add(Arguments.of(row, DataType.FLOAT));
        return cases.stream();
    }

    /** The decode has to be provable on the nd4j-native artifact: its CPU lane serves every row of the family. */
    @ParameterizedTest(name = "{0}/{1}")
    @MethodSource("cpuLaneCells")
    void theCpuLaneTakesEveryRowOfTheFamily(String row, DataType dtype) {
        final LaneUnderTest lane = LaneUnderTest.CPU_MLIR;
        lane.requireCatalog();
        assertEquals("CENTRAL_TYPED_ADMISSION", lane.callVerdict(row, dtype, dtype),
                lane + "/" + row + "/" + dtype + ": " + lane.callCause(row, dtype, dtype));
    }

    // ---- 3. every GGML format through every lane --------------------------------------------------------------

    static Stream<Arguments> ggmlDequantizeCases() {
        final List<Arguments> cases = new ArrayList<>();
        for (LaneUnderTest lane : LANES) {
            for (int format = 0; format < FORMATS.length; ++format) {
                cases.add(Arguments.of(lane, format, DataType.FLOAT, DataType.UINT8, 1));
                cases.add(Arguments.of(lane, format, DataType.HALF, DataType.UINT8, 1));
            }
            // Representative formats: a 32-element block, the K-quants, an IQ grid and a ternary format.
            for (int format : new int[] {0, 4, 8, 10, 19, 21}) {
                cases.add(Arguments.of(lane, format, DataType.BFLOAT16, DataType.UINT8, 1));
                cases.add(Arguments.of(lane, format, DataType.DOUBLE, DataType.UINT8, 1));
                cases.add(Arguments.of(lane, format, DataType.FLOAT, DataType.INT8, 1));
                cases.add(Arguments.of(lane, format, DataType.FLOAT, DataType.UINT8, 2));
            }
        }
        return cases.stream();
    }

    @ParameterizedTest(name = "{0}/ggml_dequantize/format={1}/out={2}/in={3}/outputRank={4}")
    @MethodSource("ggmlDequantizeCases")
    void ggmlDequantizeMatchesNativeBitForBit(LaneUnderTest lane, int format, DataType output, DataType storage,
                                              int outputRank) {
        assumeLaneTakes(lane, "ggml_dequantize", output);
        final int elements = blockElements(format);
        final int blocks = elements == 32 ? 16 : 8;
        final INDArray packed = bytes(blockInts(format, blocks, 0xC0DEL + format, false), storage);
        final long[] iArgs = outputRank == 1
                ? new long[] {format, outputCode(output), (long) blocks * elements}
                : new long[] {format, outputCode(output), blocks, elements};
        assertLaneMatchesNative(lane, "ggml_dequantize", new INDArray[] {packed}, iArgs, new double[0],
                lane + "/ggml_dequantize/" + FORMATS[format] + "/" + output + "/" + storage + "/rank" + outputRank);
    }

    // ---- 4. fp8_dequantize ---------------------------------------------------------------------------------------

    static Stream<Arguments> fp8Cases() {
        final List<Arguments> cases = new ArrayList<>();
        for (LaneUnderTest lane : LANES)
            for (int outputType = 0; outputType <= 1; ++outputType)
                for (int fp8Format = 0; fp8Format <= 1; ++fp8Format)
                    cases.add(Arguments.of(lane, outputType, fp8Format));
        return cases.stream();
    }

    /** All 256 code bytes (rows of 64) times one scale per row: a negative, a non-power-of-two and a zero scale. */
    @ParameterizedTest(name = "{0}/fp8_dequantize/outputType={1}/fp8Format={2}")
    @MethodSource("fp8Cases")
    void fp8DequantizeMatchesNativeBitForBit(LaneUnderTest lane, int outputType, int fp8Format) {
        assumeLaneTakes(lane, "fp8_dequantize", DataType.FLOAT);
        if (outputType == 1) assumeLaneTakes(lane, "fp8_dequantize", DataType.HALF);
        final int[] codes = new int[256];
        for (int i = 0; i < codes.length; ++i) codes[i] = (byte) i;
        final INDArray quantized = Nd4j.createFromArray(codes).castTo(DataType.INT8).reshape(4, 64);
        final INDArray scales = Nd4j.createFromArray(new float[] {1.0f, -0.5f, 0.3f, 0.0f});
        assertLaneMatchesNative(lane, "fp8_dequantize", new INDArray[] {quantized, scales},
                new long[] {outputType, fp8Format}, new double[0],
                lane + "/fp8_dequantize/outputType=" + outputType + "/fp8Format=" + fp8Format);
    }

    // ---- 5. kv_cache_dequantize ----------------------------------------------------------------------------------

    private static final float[] KV_SCALES = {1.0f, -0.5f, 0.3f, 0.0f, 2.0f, -1.5f, 0.125f, 3.0f};

    static Stream<Arguments> kvCases() {
        final List<Arguments> cases = new ArrayList<>();
        for (LaneUnderTest lane : LANES)
            for (DataType storage : new DataType[] {DataType.UINT8, DataType.INT8}) {
                // KVQuantFormat INT8 = 0, FP8_E4M3 = 1, FP8_E5M2 = 2: one code byte per element, 4 rows of 64.
                for (int format = 0; format <= 2; ++format) cases.add(Arguments.of(lane, format, storage, 4, 64));
                // INT4 = 3: the compact layout, ceil(rowLen / 2) bytes per row; 8 rows of 64 elements hold all 256 bytes,
                // 5 rows of 7 elements end each row on a half-used byte.
                cases.add(Arguments.of(lane, 3, storage, 8, 64));
                cases.add(Arguments.of(lane, 3, storage, 5, 7));
            }
        return cases.stream();
    }

    @ParameterizedTest(name = "{0}/kv_cache_dequantize/format={1}/in={2}/rows={3}/rowLen={4}")
    @MethodSource("kvCases")
    void kvCacheDequantizeMatchesNativeBitForBit(LaneUnderTest lane, int format, DataType storage, int rows,
                                                 int rowLen) {
        assumeLaneTakes(lane, "kv_cache_dequantize", DataType.FLOAT);
        final int codeBytes = format == 3 ? (rowLen + 1) / 2 : rowLen;
        final int[] codes = new int[rows * codeBytes];
        final Bytes random = new Bytes(0xCAC4E + format);
        for (int i = 0; i < codes.length; ++i) codes[i] = codes.length == 256 ? i : random.next();
        final INDArray quantized = bytes(codes, storage).reshape(rows, codeBytes);
        final INDArray scales = Nd4j.createFromArray(Arrays.copyOf(KV_SCALES, rows));
        // An INT4 row does not determine its element count (ceil(rowLen / 2) bytes hold 2k - 1 and 2k elements), so the
        // call states it as iArg 1; the other formats leave it to the row width.
        final long[] iArgs = format == 3 ? new long[] {format, rowLen} : new long[] {format};
        assertLaneMatchesNative(lane, "kv_cache_dequantize", new INDArray[] {quantized, scales}, iArgs, new double[0],
                lane + "/kv_cache_dequantize/format=" + format + "/" + storage + "/" + rows + "x" + rowLen);
    }

    // ---- 6. quantize_q4_0 / quantize_q8_0 ----------------------------------------------------------------------------

    /**
     * Four blocks of 32. Every value is a multiple of 1/8 below 256, so it is exact in every float storage, and every
     * block's scale is a power of two, so {@code x * id} is exact (the same bits with or without a fused multiply-add
     * in the native loop). Block 0: amax 127 (d = 1), every half-integer a tie, round half away from zero. Block 1:
     * amax 254 (d = 2, id = 1/2), every odd value a tie. Block 2: zeros and negative zeros (scale 0). Block 3: a
     * negative largest (d = 1/2, id = 2).
     */
    private static double[] q8_0Values() {
        final double[] values = new double[128];
        final double[] ties = {127, 0.5, -0.5, 1.5, -1.5, 2.5, -2.5, 3.5, -3.5, 4.5, -4.5, 0, 63.5, -63.5, 100.5,
                -100.5, 126.5, -126.5, 10, -10, 1, -1, 0.25, -0.25, 0.75, -0.75, 5.5, -5.5, 6.5, -6.5, 7.5, -7.5};
        System.arraycopy(ties, 0, values, 0, 32);
        values[32] = 254;
        for (int i = 1; i < 32; ++i) values[32 + i] = (i % 2 == 1 ? 1 : -1) * (2 * i - 1);
        for (int i = 0; i < 32; ++i) values[64 + i] = i % 3 == 0 ? -0.0 : 0.0;
        values[96] = -63.5;
        for (int i = 1; i < 32; ++i) values[96 + i] = (((i * 5 + 3) % 33) - 16) / 4.0;
        return values;
    }

    /**
     * Four blocks of 32 on a 1/8 grid. Block 0: the first largest magnitude is -8 (d = 1) and a later +8 ties it
     * without replacing it, with truncation cases (2.25 -> 10.75 -> 10). Block 1: +8 first, -8 later (d = -1). Block 2:
     * zeros and negative zeros (d = -0.0, id = 0). Block 3: +4 first, -4 later (d = -1/2, id = -2).
     */
    private static double[] q4_0Values() {
        final double[] values = new double[128];
        final double[] first = {-8, 7, 0, -0.5, 1.5, 2.25, -1, -7.5, 3, -3.25, 4.75, -4.75, 5.5, -5.5, 6.25, -6.25,
                0.125, -0.125, 0.875, -0.875, 8, 7.875, -7.875, 2, -2, 1, -1, 0.5, -0.5, 0.25, -0.25, 6};
        System.arraycopy(first, 0, values, 0, 32);
        values[32] = 8;
        values[33] = -8;
        for (int i = 2; i < 32; ++i) values[32 + i] = (((i * 7 + 5) % 65) - 32) / 8.0;
        for (int i = 0; i < 32; ++i) values[64 + i] = i % 4 == 1 ? -0.0 : 0.0;
        values[96] = 4;
        for (int i = 1; i < 32; ++i) values[96 + i] = i == 17 ? -4 : (((i * 5 + 3) % 33) - 16) / 8.0;
        return values;
    }

    static Stream<Arguments> quantizeCases() {
        final List<Arguments> cases = new ArrayList<>();
        for (LaneUnderTest lane : LANES)
            for (String row : Arrays.asList("quantize_q4_0", "quantize_q8_0"))
                for (DataType dtype : FLOATS) cases.add(Arguments.of(lane, row, dtype));
        return cases.stream();
    }

    @ParameterizedTest(name = "{0}/{1}/{2}")
    @MethodSource("quantizeCases")
    void quantizeRowsMatchNativeBitForBit(LaneUnderTest lane, String row, DataType dtype) {
        assumeLaneTakes(lane, row, dtype);
        final double[] values = "quantize_q4_0".equals(row) ? q4_0Values() : q8_0Values();
        final INDArray input = Nd4j.createFromArray(values).castTo(dtype);
        assertLaneMatchesNative(lane, row, new INDArray[] {input}, new long[0], new double[0],
                lane + "/" + row + "/" + dtype);
    }

    /**
     * Quantize inputs of rank 2 to 4. Native takes the input as one flat buffer of {@code lengthOf()} floats
     * ({@code helpers/cpu/ggml_quantize.cpp} reads {@code bufferAsT<float>()} at {@code x + block * 32 + j}), so the
     * 32-element blocks run over the input's C-order stream whatever its shape: the rows' {@code GATHERED_FLAT} placement
     * presents any dense C-order input as that stream, and the dispatcher states each gather over the input's own axes
     * ({@code resolveFlatGathers}). The shapes cut the blocks across rows (a block spans four rows of 8, or half a row of
     * 64), nest them (rank 3 and 4) and, at six blocks, use extents that are not powers of two, so a coordinate comes
     * from the integer quotient and remainder instead of a shift and a mask.
     */
    private static final long[][] QUANTIZE_SHAPES = {{4, 32}, {2, 64}, {8, 16}, {16, 8}, {2, 2, 32}, {2, 4, 16},
            {4, 2, 16}, {8, 2, 8}, {2, 2, 2, 16}, {6, 32}, {12, 16}, {2, 3, 32}, {3, 4, 16}};

    /**
     * {@code blocks} blocks of 32 values: the four curated blocks, then each again at half scale (a power of two, so
     * every value and every scale stays exact in every storage and distinct blocks hold distinct bytes).
     */
    private static double[] quantizeStream(String row, int blocks) {
        final double[] curated = "quantize_q4_0".equals(row) ? q4_0Values() : q8_0Values();
        final double[] values = new double[blocks * 32];
        for (int block = 0; block < blocks; ++block)
            for (int i = 0; i < 32; ++i)
                values[block * 32 + i] = curated[(block % 4) * 32 + i] * (block < 4 ? 1.0 : 0.5);
        return values;
    }

    static Stream<Arguments> quantizeRankCases() {
        final List<Arguments> cases = new ArrayList<>();
        for (LaneUnderTest lane : LANES)
            for (String row : Arrays.asList("quantize_q4_0", "quantize_q8_0"))
                for (DataType dtype : new DataType[] {DataType.FLOAT, DataType.HALF})
                    for (long[] shape : QUANTIZE_SHAPES) cases.add(Arguments.of(lane, row, dtype, shape));
        return cases.stream();
    }

    @ParameterizedTest(name = "{0}/{1}/{2}/{3}")
    @MethodSource("quantizeRankCases")
    void quantizeRowsOfEveryRankMatchNativeBitForBit(LaneUnderTest lane, String row, DataType dtype, long[] shape) {
        assumeLaneTakes(lane, row, dtype);
        long elements = 1;
        for (long extent : shape) elements *= extent;
        final INDArray input =
                Nd4j.createFromArray(quantizeStream(row, (int) (elements / 32))).castTo(dtype).reshape('c', shape);
        assertArrayEquals(shape, input.shape(), "the input has the rank and extents under test");
        assertLaneMatchesNative(lane, row, new INDArray[] {input}, new long[0], new double[0],
                lane + "/" + row + "/" + dtype + "/" + Arrays.toString(shape));
    }

    // ---- 7. the ggml_qmatmul family ---------------------------------------------------------------------------------

    static Stream<Arguments> qmatmulCases() {
        final List<Arguments> cases = new ArrayList<>();
        for (LaneUnderTest lane : LANES) {
            // Native serves every GGML block format 0..22 in all four rows (helpers::ggmlQMatMulBytesPerBlock).
            for (int format = 0; format < FORMATS.length; ++format) {
                cases.add(Arguments.of(lane, "ggml_qmatmul", format));
                cases.add(Arguments.of(lane, "ggml_qmatmul_bp", format));
                cases.add(Arguments.of(lane, "ggml_qmatmul_lora", format));
                cases.add(Arguments.of(lane, "ggml_qmatmul_lora_bp", format));
            }
        }
        return cases.stream();
    }

    /**
     * Activations, LoRA factors and gradients are -1 / 0 / 1 and every block scale a power of two from 2^-6 to 2^-4, so
     * each dequantized weight, product and partial sum is an integer multiple of 2^-6 below 2^23 of those steps
     * (K <= 256, a dequantized weight at most 16384 steps): exact in FLOAT32. The central GEMM's accumulation order
     * therefore cannot differ from native's serial one, and the whole call, decode included, compares bit for bit.
     */
    @ParameterizedTest(name = "{0}/{1}/format={2}")
    @MethodSource("qmatmulCases")
    void quantizedMatmulFamilyMatchesNativeBitForBit(LaneUnderTest lane, String row, int format) {
        assumeLaneTakes(lane, row, DataType.FLOAT);
        final int m = 2;
        final int n = 3;
        final int rank = 2;
        final int k = blockElements(format) == 32 ? 64 : 256;
        final int blocks = n * (k / blockElements(format));
        final INDArray weights = bytes(blockInts(format, blocks, 0x5EEDL + format, true), DataType.INT8);
        final INDArray x = ternary(m, k, 1);
        final String context = lane + "/" + row + "/" + FORMATS[format];
        switch (row) {
            case "ggml_qmatmul":
                assertLaneMatchesNative(lane, row, new INDArray[] {x, weights}, new long[] {format, n, k, 0},
                        new double[0], context);
                break;
            case "ggml_qmatmul_bp":
                assertLaneMatchesNative(lane, row, new INDArray[] {x, weights, ternary(m, n, 4)},
                        new long[] {format, n, k}, new double[0], context);
                break;
            case "ggml_qmatmul_lora":
                assertLaneMatchesNative(lane, row, new INDArray[] {x, weights, ternary(rank, k, 2), ternary(n, rank, 3)},
                        new long[] {format, n, k, 0}, new double[] {0.5}, context);
                break;
            case "ggml_qmatmul_lora_bp":
                assertLaneMatchesNative(lane, row,
                        new INDArray[] {x, weights, ternary(rank, k, 2), ternary(n, rank, 3), ternary(m, n, 4)},
                        new long[] {format, n, k}, new double[] {0.5}, context);
                break;
            default:
                fail("no quantized matmul case for " + row);
        }
    }

    // ---- 7b. the ggml_qmatmul forward rows on random operands ------------------------------------------------------

    private static final int RANDOM_M = 3;
    private static final int RANDOM_N = 5;
    private static final int RANDOM_RANK = 3;
    // Not a power of two, so the scaling multiply of ggml_qmatmul_lora rounds.
    private static final double RANDOM_SCALING = 0.3;
    // Binary16 scales of ordinary magnitude and both signs: 0.3333, -0.3333, 1, -1, 0.1, -0.1, 0.75, -0.0625.
    private static final int[] HALF_VARIED = {0x3555, 0xB555, 0x3C00, 0xBC00, 0x2E66, 0xAE66, 0x3A00, 0xAC00};

    /**
     * Whether native keeps one serial ascending K chain per output element, the association a lane that expands the
     * contraction reproduces. nd4j-native does: ggml_qmatmul ({@code helpers/cpu/ggml_qmatmul.cpp}, {@code acc += av *
     * w} over all of K) and, without an external BLAS, matmul ({@code usualGemm}). The CUDA artifact's ggml_qmatmul
     * reduces per-lane partial sums through a warp or block tree ({@code helpers/cuda/ggml_qmatmul.cu}), an
     * association no contraction hint ({@code TensorTokenArgs::contractLanes}) states: there a lane that folds the
     * chain itself is RED against native's tree until contractlanes-tree states it (ADR-0184 §5), never enveloped.
     */
    private static boolean nativeFoldsOneSerialChain() {
        return true;
    }

    /**
     * Runs {@code body} with the external BLAS withdrawn where native folds a serial chain, so the LoRA GEMMs of
     * ggml_qmatmul_lora are libnd4j's own K chain, as the harness's native baseline runs them
     * ({@code BlasHelper::ThreadDelegationOff}), and not a BLAS's blocked order.
     */
    private static void withOwnGemm(Runnable body) {
        if (!nativeFoldsOneSerialChain()) {
            body.run();
            return;
        }
        final boolean previousBlas = Nd4j.getEnvironment().isEnableBlas();
        Nd4j.getEnvironment().setEnableBlas(false);
        try {
            body.run();
        } finally {
            Nd4j.getEnvironment().setEnableBlas(previousBlas);
        }
    }

    /** The reduction length: four blocks per weight row of a 32-element format, two of a 256-element one. */
    private static int randomK(int format) {
        return blockElements(format) == 32 ? 128 : 512;
    }

    /**
     * {@code n} weight rows of {@code k} packed elements: random block bytes, with the binary16 scale of every block
     * overwritten by {@link #HALF_VARIED} (Q8_0 and the K-quants this section runs hold binary16 scales only). A
     * decoded weight is an integer times a scale that is not a power of two, so its products with the activations and
     * the partial sums of the K chain round.
     */
    private static INDArray randomPackedWeights(int format, int n, int k, long seed) {
        final int blocks = n * (k / blockElements(format));
        final int[] data = blockInts(format, blocks, seed, false);
        final int[] halfOffsets = halfScaleOffsets(format);
        for (int block = 0; block < blocks; ++block)
            for (int field = 0; field < halfOffsets.length; ++field)
                put16(data, block * BLOCK_BYTES[format] + halfOffsets[field],
                        HALF_VARIED[(block + 3 * field) % HALF_VARIED.length]);
        return bytes(data, DataType.INT8);
    }

    /**
     * {@code rows x cols} FLOAT32 of both signs and magnitudes from 2^-3 to 2^4, each a 9-bit significand: a product
     * with a decoded weight is not representable and a partial sum rounds, so another K association gives other bits.
     */
    private static INDArray varied(int rows, int cols, long seed) {
        final Bytes random = new Bytes(seed);
        final float[] values = new float[rows * cols];
        for (int i = 0; i < values.length; ++i) {
            final double significand = 1.0 + random.next() / 256.0;
            final int exponent = (random.next() & 7) - 3;
            final double sign = (random.next() & 1) == 0 ? 1.0 : -1.0;
            values[i] = (float) (sign * Math.scalb(significand, exponent));
        }
        return Nd4j.createFromArray(values).reshape(rows, cols);
    }

    private static INDArray[] randomQmatmulInputs(String row, int format) {
        final int k = randomK(format);
        final INDArray weights = randomPackedWeights(format, RANDOM_N, k, 0xBEEF00L + format);
        final INDArray x = varied(RANDOM_M, k, 0xA0L + format);
        if ("ggml_qmatmul".equals(row)) return new INDArray[] {x, weights};
        return new INDArray[] {x, weights, varied(RANDOM_RANK, k, 0xB0L + format),
                varied(RANDOM_N, RANDOM_RANK, 0xC0L + format)};
    }

    /** quantType, N, K and the FLOAT32 output code of the forward rows. */
    private static long[] randomQmatmulIArgs(int format) {
        return new long[] {format, RANDOM_N, randomK(format), outputCode(DataType.FLOAT)};
    }

    private static double[] randomQmatmulTArgs(String row) {
        return "ggml_qmatmul_lora".equals(row) ? new double[] {RANDOM_SCALING} : new double[0];
    }

    /**
     * The per-element {@link MatmulContractionBound} of the call, the central statement of how far two valid
     * summation orders of its K products sit apart (ADR-0141). The decode is bit-exact on every lane, so the bound is
     * the matmul bound over native's own decoded FLOAT32 weights; ggml_qmatmul_lora is lora_matmul over those weights
     * (the weight transposed), whose two further contractions and scaling multiply {@link PeftMatmulBound} adds.
     */
    private static INDArray randomQmatmulBound(String row, int format, INDArray[] inputs) {
        final INDArray decoded = nativeOutputs("ggml_dequantize", new INDArray[] {inputs[1]},
                new long[] {format, outputCode(DataType.FLOAT), RANDOM_N, randomK(format)}, new double[0])[0];
        final double unitRoundoff = MatmulContractionBound.unitRoundoff(DataType.FLOAT);
        if ("ggml_qmatmul".equals(row))
            return MatmulContractionBound.bound(inputs[0], decoded, false, true, false, 1.0, unitRoundoff);
        return PeftMatmulBound.loraMatmul(inputs[0], decoded, inputs[2], inputs[3], RANDOM_SCALING, true,
                unitRoundoff)[0];
    }

    /**
     * {@code row}'s outputs on the reference lane. The harness runs the whole-tensor and the streamed reference lanes
     * and answers only when they agree with each other bit for bit, so a non-empty verdict names the disagreement or
     * the decline.
     */
    private static INDArray[] referenceLaneOutputs(String row, INDArray[] inputs, long[] iArgs, double[] tArgs,
                                                   String context) {
        final DynamicCustomOp op = DynamicCustomOp.builder(row).addInputs(inputs).build();
        if (tArgs.length > 0) op.addTArgument(tArgs);
        if (iArgs.length > 0) op.addIArgument(iArgs);
        final OpContext opContext = KernelCatalogConstruction.eagerContextWithOutputs(op);
        try {
            final String verdict =
                    Nd4j.getNativeOps().evaluateOpOnReferenceLane(null, op.opHash(), opContext.contextPointer());
            assertEquals("", verdict, context + ": the reference lane evaluates the call");
            final List<INDArray> produced = opContext.getOutputArrays();
            final INDArray[] copies = new INDArray[produced.size()];
            for (int i = 0; i < copies.length; ++i) copies[i] = produced.get(i).dup();
            return copies;
        } finally {
            try {
                opContext.close();
            } catch (Exception e) {
                throw new RuntimeException(context + ": failed to close the reference-lane OpContext", e);
            }
        }
    }

    static Stream<Arguments> randomQmatmulRows() {
        final List<Arguments> cases = new ArrayList<>();
        // Native's forward kernels serve every GGML block format 0..22.
        for (String row : Arrays.asList("ggml_qmatmul", "ggml_qmatmul_lora"))
            for (int format = 0; format < FORMATS.length; ++format) cases.add(Arguments.of(row, format));
        return cases.stream();
    }

    static Stream<Arguments> randomQmatmulLaneCases() {
        final List<Arguments> cases = new ArrayList<>();
        for (LaneUnderTest lane : LANES)
            for (String row : Arrays.asList("ggml_qmatmul", "ggml_qmatmul_lora"))
                for (int format = 0; format < FORMATS.length; ++format) cases.add(Arguments.of(lane, row, format));
        return cases.stream();
    }

    /**
     * Random operands make the contraction's association show: a chain folded in another order rounds to other bits.
     * The reference lane folds one serial ascending K chain from zero with separately rounded products and sums, as
     * native's {@code acc += av * w} does (the CPU helper), so its output is native's bits exactly, the decode
     * included, on every artifact. Where native's kernel is not that chain (the CUDA kernel reduces through
     * warpReduceSum/blockReduceSum, an association contractLanes cannot state) the case is RED until the root fix
     * lands (contractlanes-tree states CUDA's warp/block tree): ADR-0184 §5 allows an envelope only for a vendor
     * contraction whose order the vendor API does not expose, never for a lane that folds the chain itself.
     */
    @ParameterizedTest(name = "reference/{0}/format={1}")
    @MethodSource("randomQmatmulRows")
    void theReferenceLaneMatchesNativeOnRandomOperands(String row, int format) {
        final INDArray[] inputs = randomQmatmulInputs(row, format);
        final long[] iArgs = randomQmatmulIArgs(format);
        final double[] tArgs = randomQmatmulTArgs(row);
        final String context = "reference lane/" + row + "/" + FORMATS[format] + "/random";
        withOwnGemm(() -> {
            final INDArray[] expected = nativeOutputs(row, inputs, iArgs, tArgs);
            final INDArray[] actual = referenceLaneOutputs(row, inputs, iArgs, tArgs, context);
            assertEquals(expected.length, actual.length, context + ": output count");
            for (int i = 0; i < expected.length; ++i)
                KernelCatalogComparison.assertBitExact(context + " output " + i, expected[i], actual[i]);
        });
    }

    /**
     * Every compiled lane on the same random operands, held to native the way ADR-0184 decision 5 states it. A lane
     * that expands the contraction (its COVERAGE_TENSOR_OP CONTRACT is not an EMIT covering FLOAT32) folds the same
     * serial chain and matches native through {@link KernelCatalogComparison#assertLaneMatchesNative}: native's bits,
     * unless the lane declares a bound for the rows it ran -- on every artifact, including one whose native kernel is
     * the CUDA warp/block tree (a red case there is the ADR-0184 §5 outcome until contractlanes-tree states the tree).
     * A lane whose CONTRACT is a vendor primitive (tl.dot, MLX
     * or StableHLO dot_general, OpenVINO MatMul, a cooperative matrix) chooses its own K order and owes native only
     * {@link MatmulContractionBound}.
     */
    @ParameterizedTest(name = "{0}/{1}/format={2}/random")
    @MethodSource("randomQmatmulLaneCases")
    void quantizedMatmulOnRandomOperandsMatchesNativeLaneAware(LaneUnderTest lane, String row, int format) {
        assumeLaneTakes(lane, row, DataType.FLOAT);
        final INDArray[] inputs = randomQmatmulInputs(row, format);
        final INDArray bound = randomQmatmulBound(row, format, inputs);
        final boolean contractionBound = lane.tensorOpEmitsCovering("CONTRACT", DataType.FLOAT);
        final List<String> rowsRan = Arrays.asList(row, "ggml_dequantize", "matmul");
        withOwnGemm(() -> assertLaneMatchesNative(lane, row, inputs, randomQmatmulIArgs(format),
                randomQmatmulTArgs(row), lane + "/" + row + "/" + FORMATS[format] + "/random",
                (label, expected, actual) -> {
                    if (contractionBound) MatmulContractionBound.assertWithin(label, expected, actual, bound);
                    else KernelCatalogComparison.assertLaneMatchesNative(lane, rowsRan, label, expected, actual);
                }));
    }

    // ---- 7c. operands native raises on are declined, never computed -------------------------------------------------

    /**
     * What {@code lane} declines of {@code row}'s call, read the way a lane is pinned
     * ({@link LaneUnderTest#selectForPlan}): the call runs once under AUTO, which compiles the plan and runs native,
     * and the lane is then selected for the plan. With {@code nativeRaises} the call is one native REQUIREs against: it
     * raises native's own error on that first call, and the segment the lane declined keeps running native, which
     * raises again. A lane that took the segment would compute where native raises, and the second call would return.
     * {@code nativeMessage} is the text native's own error carries (the executioner wraps it; it is found through the
     * cause chain, {@link #messageChain}): a call that raised something else raised for another reason than the one
     * the case is about. It is ignored when {@code nativeRaises} is false.
     */
    private static List<String> declinesOfLane(LaneUnderTest lane, String row, INDArray[] inputs, long[] iArgs,
                                               double[] tArgs, DataType outputType, boolean nativeRaises,
                                               String context, String nativeMessage) {
        final boolean previousDsp = InferenceSession.isDynamicShapePlanEnabled();
        final Runnable restoreEnvironment = lane.applyEnvironment();
        try (SameDiff sd = SameDiff.create()) {
            InferenceSession.setDynamicShapePlanEnabled(true);
            final SDVariable[] variables = new SDVariable[inputs.length];
            final Map<String, INDArray> feeds = new LinkedHashMap<>();
            for (int i = 0; i < inputs.length; i++) {
                variables[i] = sd.placeHolder("in" + i, inputs[i].dataType(), inputs[i].shape());
                feeds.put(variables[i].name(), inputs[i]);
            }
            final List<DataType> outputTypes = Arrays.asList(outputType);
            final DynamicCustomOp graphOp = new DynamicCustomOp(row, sd, variables, false) {
                @Override
                public List<DataType> calculateOutputDataTypes(List<DataType> inputTypes) {
                    return outputTypes;
                }

                @Override
                public int getNumOutputs() {
                    return 1;
                }
            };
            if (tArgs.length > 0) graphOp.addTArgument(tArgs);
            if (iArgs.length > 0) graphOp.addIArgument(iArgs);
            final String output = graphOp.outputVariables()[0].name();
            sd.setGraphExecutionMode(lane.mode);
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);
            final Runnable call = () -> sd.output(feeds, output);
            if (nativeRaises) {
                final RuntimeException first = assertThrows(RuntimeException.class, call::run,
                        context + ": native raises on the first call");
                assertTrue(messageChain(first).contains(nativeMessage),
                        context + ": native raised something other than \"" + nativeMessage + "\" on the first call: "
                                + messageChain(first));
                // A call that raised may have left no native plan; compiling is a no-op where it left one.
                sd.compileNativeDynamicShapePlan(output);
            } else {
                call.run();
            }
            final List<String> declines = lane.selectForPlan(sd.dsp(), context);
            if (nativeRaises) {
                final RuntimeException second = assertThrows(RuntimeException.class, call::run,
                        context + ": the declined segment runs native, which raises again");
                assertTrue(messageChain(second).contains(nativeMessage),
                        context + ": the declined segment raised something other than \"" + nativeMessage + "\": "
                                + messageChain(second));
            }
            return declines;
        } finally {
            restoreEnvironment.run();
            InferenceSession.setDynamicShapePlanEnabled(previousDsp);
        }
    }

    /**
     * ggml_dequantize THROWs a packed buffer holding fewer than the whole blocks its output needs ("truncated packed
     * block buffer", {@code helpers/cpu/ggml_dequantize.cpp}). The body reads the bytes at computed offsets and bounds
     * nothing itself, so the row declares the extent ({@code KernelSpec::operandExtent}) and a buffer one byte short of
     * its blocks is declined, where the same call with the whole blocks is taken.
     */
    @Test
    void aPackedBufferShortOfItsBlocksIsDeclinedAndNativeRaises() {
        final LaneUnderTest lane = LaneUnderTest.CPU_MLIR;
        assumeLaneTakes(lane, "ggml_dequantize", DataType.FLOAT);
        final int format = 4;
        final int blocks = 3;
        final long[] iArgs = {format, outputCode(DataType.FLOAT), (long) blocks * blockElements(format)};
        final int[] whole = blockInts(format, blocks, 0xD0L, false);
        final String context = lane + "/ggml_dequantize/" + FORMATS[format];
        assertTrue(declinesOfLane(lane, "ggml_dequantize", new INDArray[] {bytes(whole, DataType.UINT8)}, iArgs,
                new double[0], DataType.FLOAT, false, context + "/whole blocks", "").isEmpty(),
                context + ": the lane takes a buffer of exactly the output's blocks");
        final INDArray truncated = bytes(Arrays.copyOf(whole, whole.length - 1), DataType.UINT8);
        assertFalse(declinesOfLane(lane, "ggml_dequantize", new INDArray[] {truncated}, iArgs, new double[0],
                DataType.FLOAT, true, context + "/one byte short", "ggml_dequantize: truncated packed block buffer")
                .isEmpty(), context + ": the lane took a packed buffer native rejects as truncated");
    }

    /**
     * The quantizers REQUIRE the element count to be a multiple of the 32-element block ({@code ggml_quantize_ops.cpp}
     * {@code quantizeImpl}). 100 elements are three whole blocks and a remainder: the shape function sizes three
     * blocks, the op raises, and the row's declared extent declines the call, where 128 elements are taken.
     */
    @ParameterizedTest(name = "{0}")
    @ValueSource(strings = {"quantize_q4_0", "quantize_q8_0"})
    void aPartialQuantizeBlockIsDeclinedAndNativeRaises(String row) {
        final LaneUnderTest lane = LaneUnderTest.CPU_MLIR;
        assumeLaneTakes(lane, row, DataType.FLOAT);
        final float[] whole = toFloats("quantize_q4_0".equals(row) ? q4_0Values() : q8_0Values());
        final String context = lane + "/" + row;
        assertTrue(declinesOfLane(lane, row, new INDArray[] {Nd4j.createFromArray(whole)}, new long[0],
                new double[0], DataType.UINT8, false, context + "/128 elements", "").isEmpty(),
                context + ": the lane takes whole blocks");
        final INDArray partial = Nd4j.createFromArray(Arrays.copyOf(whole, 100));
        assertFalse(declinesOfLane(lane, row, new INDArray[] {partial}, new long[0], new double[0], DataType.UINT8,
                true, context + "/100 elements", "quantize: element count (100) must be a multiple of 32").isEmpty(),
                context + ": the lane took an element count native rejects");
    }

    /** The forward quantized-matmul rows on one geometry: N = 3 weight rows, M = 2 activations, LoRA rank 2. */
    private static INDArray[] qmatmulCallInputs(String row, int format, int k, int packedBlocks) {
        return qmatmulCallInputs(row, k, bytes(blockInts(format, packedBlocks, 0xE0L + format, true), DataType.INT8));
    }

    /** The call of {@link #qmatmulCallInputs(String, int, int, int)} over the given packed weights. */
    private static INDArray[] qmatmulCallInputs(String row, int k, INDArray weights) {
        final INDArray x = ternary(2, k, 1);
        if ("ggml_qmatmul".equals(row)) return new INDArray[] {x, weights};
        return new INDArray[] {x, weights, ternary(2, k, 2), ternary(3, 2, 3)};
    }

    /** The quantType is an int64 iArg like the others: a case may name one no int holds. */
    private static long[] qmatmulCallIArgs(long quantType, int k) {
        return new long[] {quantType, 3, k, outputCode(DataType.FLOAT)};
    }

    private static double[] qmatmulCallTArgs(String row) {
        return "ggml_qmatmul_lora".equals(row) ? new double[] {0.5} : new double[0];
    }

    /** Q8_0, N = 3 rows of K = 64: two 34-byte blocks a row, six blocks, the geometry both forward ops accept. */
    @ParameterizedTest(name = "{0}")
    @ValueSource(strings = {"ggml_qmatmul", "ggml_qmatmul_lora"})
    void theQmatmulForwardRowsTakeTheGeometryNativeAccepts(String row) {
        final LaneUnderTest lane = LaneUnderTest.CPU_MLIR;
        assumeLaneTakes(lane, row, DataType.FLOAT);
        final String context = lane + "/" + row + "/Q8_0 N=3 K=64";
        assertTrue(declinesOfLane(lane, row, qmatmulCallInputs(row, 4, 64, 6), qmatmulCallIArgs(4, 64),
                qmatmulCallTArgs(row), DataType.FLOAT, false, context, "").isEmpty(),
                context + ": the lane takes the geometry native accepts");
    }

    /** One activation row more than 65536: past the largest gridDim.y (65535) a CUDA launch may have. */
    private static final int MANY_ACTIVATION_ROWS = 65537;

    /**
     * INC-df93c3892d51: native {@code ggml_qmatmul} takes any number of activation rows. The CUDA kernels once ran one
     * grid row per activation row (grid.y = M), and gridDim.y stops at 65535, so 65537 rows were an invalid-configuration
     * launch; they now stride over the rows. Each output row depends only on its own activation row, so the reference for
     * a slice of rows is the same op over just that slice, a launch of three rows: the first rows, the rows across the
     * grid-y limit and the last rows of the 65537-row result must equal it bit for bit. On a host artifact this is the
     * control. Q8_0 / Q4_K / Q6_K run the dedicated kernels; Q4_0 (a 32-element format) and IQ4_XS (a 256-element one)
     * run the generic warp and block kernels, which stride over the rows the same way.
     */
    @ParameterizedTest(name = "format={0}")
    @ValueSource(ints = {4, 8, 10, 0, 19})
    void nativeQmatmulCoversMoreActivationRowsThanOneGridAxisHolds(int format) {
        final int k = blockElements(format);
        final int n = 2;
        final INDArray weights = randomPackedWeights(format, n, k, 0xD1F9L + format);
        final INDArray x = varied(MANY_ACTIVATION_ROWS, k, 0xD2F9L + format);
        final long[] iArgs = {format, n, k, outputCode(DataType.FLOAT)};
        final String context = "ggml_qmatmul/format=" + format + "/M=" + MANY_ACTIVATION_ROWS;
        final INDArray all = nativeOutputs("ggml_qmatmul", new INDArray[] {x, weights}, iArgs, new double[0])[0];
        assertArrayEquals(new long[] {MANY_ACTIVATION_ROWS, n}, all.shape(), context + ": output shape");
        for (int start : new int[] {0, 65533, MANY_ACTIVATION_ROWS - 3}) {
            final INDArray rows = x.get(NDArrayIndex.interval(start, start + 3), NDArrayIndex.all()).dup('c');
            final INDArray expected =
                    nativeOutputs("ggml_qmatmul", new INDArray[] {rows, weights}, iArgs, new double[0])[0];
            KernelCatalogComparison.assertBitExact(context + " rows " + start + ".." + (start + 2), expected,
                    all.get(NDArrayIndex.interval(start, start + 3), NDArrayIndex.all()).dup('c'));
        }
    }

    static Stream<Arguments> qmatmulCallsNativeRejects() {
        return Stream.of(
                // K = 48 is one and a half Q8_0 blocks; N * K = 144 elements need five whole blocks, which the
                // dequantize node alone accepts, and native REQUIREs K % 32 == 0.
                Arguments.of("ggml_qmatmul", 4, 48, 5, "K is not a whole number of blocks"),
                Arguments.of("ggml_qmatmul_lora", 4, 48, 5, "K is not a whole number of blocks"),
                // Both forward ops REQUIRE exactly N * (K / 32) * 34 bytes (one rule,
                // helpers::ggmlQMatMulWeightsMismatch): a block more and a block fewer both raise. A lora call a
                // block short used to read past its buffer.
                Arguments.of("ggml_qmatmul", 4, 64, 7, "a block more than N * (K / 32)"),
                Arguments.of("ggml_qmatmul_lora", 4, 64, 7, "a block more than N * (K / 32)"),
                Arguments.of("ggml_qmatmul", 4, 64, 5, "a block fewer than N * (K / 32)"),
                Arguments.of("ggml_qmatmul_lora", 4, 64, 5, "a block fewer than N * (K / 32)"));
    }

    /**
     * The fused forward ops REQUIRE what the dequantize node alone does not state: a K that is whole blocks and the
     * exact packed length (section 7d holds the quantType that names no format) (the one rule of ggml_qmatmul and
     * ggml_qmatmul_lora, {@code helpers::ggmlQMatMulWeightsMismatch}). Each call below is one the graph (the node
     * decoding the weights, the central GEMM contracting them) would compute and native raises on; the graph declares
     * the extent ({@code RowGraph::operandExtent}, that same function) and the lane declines it. Section 7d holds the
     * lengths that are no whole number of blocks, the int64 quantType, and the text of native's error.
     */
    @ParameterizedTest(name = "{0}/format={1}/K={2}/blocks={3}: {4}")
    @MethodSource("qmatmulCallsNativeRejects")
    void aQmatmulCallNativeRejectsIsDeclinedAndNativeRaises(String row, int format, int k, int packedBlocks,
                                                            String why) {
        final LaneUnderTest lane = LaneUnderTest.CPU_MLIR;
        assumeLaneTakes(lane, row, DataType.FLOAT);
        final String context = lane + "/" + row + "/" + FORMATS[format] + "/K=" + k + "/blocks=" + packedBlocks;
        // Every case is the forward ops' weights rule (a K that is no whole number of blocks, a packed length that is
        // not the geometry's): both REQUIREs print the row's name, a colon and the rule's reason.
        assertFalse(declinesOfLane(lane, row, qmatmulCallInputs(row, format, k, packedBlocks),
                qmatmulCallIArgs(format, k), qmatmulCallTArgs(row), DataType.FLOAT, true, context, row + ": ")
                .isEmpty(), context + ": the lane took a call native raises on (" + why + ")");
    }

    // ---- 7d. the packed weights of the forward ops: one rule, native's own text -------------------------------------

    /**
     * {@link #qmatmulCallInputs(String, int, int, int)} with the packed weights {@code packedBytes} bytes long: the
     * stream of whole {@code format} blocks that holds them, cut to length. A case varies the length alone, a length
     * that is no whole number of blocks included.
     */
    private static INDArray[] qmatmulCallInputsOfLength(String row, int format, int k, int packedBytes) {
        final int wholeBlocks = (packedBytes + BLOCK_BYTES[format] - 1) / BLOCK_BYTES[format];
        final int[] stream = Arrays.copyOf(blockInts(format, wholeBlocks, 0xE0L + format, true), packedBytes);
        return qmatmulCallInputs(row, k, bytes(stream, DataType.INT8));
    }

    /** The message of {@code raised} and of each cause under it: wherever the executioner put native's text. */
    private static String messageChain(Throwable raised) {
        final StringBuilder chain = new StringBuilder();
        for (Throwable cause = raised; cause != null; cause = cause.getCause())
            chain.append(cause.getMessage()).append('\n');
        return chain.toString();
    }

    /**
     * Calls the weights rule of the forward ops rejects, each with the reason
     * {@code helpers::ggmlQMatMulWeightsMismatch} gives it. The geometry is Q8_0 (32-element blocks of 34 bytes),
     * N = 3 rows of K = 64: two blocks a row, 204 bytes. ggml_qmatmul and ggml_qmatmul_lora REQUIRE that one function,
     * so both take every case.
     */
    static Stream<Arguments> forwardWeightsNativeRejects() {
        final List<Arguments> cases = new ArrayList<>();
        for (String row : Arrays.asList("ggml_qmatmul", "ggml_qmatmul_lora")) {
            // One byte short is the read past the end of the buffer the length rule exists for; one byte too many is
            // the weight of other dimensions than the call names. A block either way is the whole-block form of both.
            for (int packedBytes : new int[] {203, 205, 170, 238})
                cases.add(Arguments.of(row, 4L, 64, packedBytes, "packedWeights length " + packedBytes
                        + " != expected 204 (N=3 K=64 bpb=34 epb=32)"));
            // quantType is an int64 iArg: 2^32 + 4 is no format, and is not Q8_0 for narrowing to an int first.
            cases.add(Arguments.of(row, (1L << 32) + 4, 64, 204, "quantType 4294967300 is not a GGML block format "
                    + "the fused op decodes (0..22)"));
            // K = 48 is one and a half Q8_0 blocks: no length makes it a matrix.
            cases.add(Arguments.of(row, 4L, 48, 170,
                    "K = 48 is not a multiple of the 32-element block of quantType 4"));
            // 23 is past the last GGML block format (TQ2_0 = 22): no geometry, so no length is checked.
            cases.add(Arguments.of(row, 23L, 64, 204, "quantType 23 is not a GGML block format the fused op "
                    + "decodes (0..22)"));
        }
        return cases.stream();
    }

    /**
     * Native raises the one rule's own text, before it reads a byte of the weights. A ggml_qmatmul_lora call whose
     * packed buffer was short used to be read past its end (ggml_qmatmul alone compared the length), and one whose
     * buffer was long computed on its prefix; the executioner's exception carries native's message, on either backend.
     */
    @ParameterizedTest(name = "{0}/quantType={1}/K={2}/bytes={3}")
    @MethodSource("forwardWeightsNativeRejects")
    void aForwardCallNativeRejectsRaisesTheOneRulesText(String row, long quantType, int k, int packedBytes,
                                                        String reason) {
        final String context = row + "/quantType=" + quantType + "/K=" + k + "/bytes=" + packedBytes;
        final RuntimeException raised = assertThrows(RuntimeException.class,
                () -> nativeOutputs(row, qmatmulCallInputsOfLength(row, 4, k, packedBytes),
                        qmatmulCallIArgs(quantType, k), qmatmulCallTArgs(row)),
                context + ": native computed a call whose weights it rejects");
        final String expected = row + ": " + reason;
        assertTrue(messageChain(raised).contains(expected),
                context + ": native raised something other than \"" + expected + "\": " + messageChain(raised));
    }

    /**
     * The lane declines each of those calls and native, which runs what the lane declined, raises again: the graph (the
     * node decoding the weights, the central GEMM contracting them) would compute where native raises. A buffer longer
     * than the geometry is rejected by the forward op's rule alone (the dequantize node reads the blocks its output
     * needs and no more), and the int64 quantType is judged at its own width by the same function.
     */
    @ParameterizedTest(name = "{0}/quantType={1}/K={2}/bytes={3}")
    @MethodSource("forwardWeightsNativeRejects")
    void theLaneDeclinesWhatTheForwardWeightsRuleRejects(String row, long quantType, int k, int packedBytes,
                                                         String reason) {
        final LaneUnderTest lane = LaneUnderTest.CPU_MLIR;
        assumeLaneTakes(lane, row, DataType.FLOAT);
        final String context = lane + "/" + row + "/quantType=" + quantType + "/K=" + k + "/bytes=" + packedBytes;
        assertFalse(declinesOfLane(lane, row, qmatmulCallInputsOfLength(row, 4, k, packedBytes),
                qmatmulCallIArgs(quantType, k), qmatmulCallTArgs(row), DataType.FLOAT, true, context,
                row + ": " + reason).isEmpty(),
                context + ": the lane took a call native raises on (" + reason + ")");
    }

    /**
     * The twin of those calls with the exact length, 204 bytes: native accepts it, the lane takes it, and the two agree
     * bit for bit (the activations and LoRA factors are -1 / 0 / 1 and the block scales powers of two, as in section
     * 7). The rule rejects the lengths around the geometry and nothing the geometry names.
     */
    @ParameterizedTest(name = "{0}")
    @ValueSource(strings = {"ggml_qmatmul", "ggml_qmatmul_lora"})
    void theExactLengthTwinIsTakenAndMatchesNativeBitForBit(String row) {
        final LaneUnderTest lane = LaneUnderTest.CPU_MLIR;
        assumeLaneTakes(lane, row, DataType.FLOAT);
        assertLaneMatchesNative(lane, row, qmatmulCallInputsOfLength(row, 4, 64, 204), qmatmulCallIArgs(4, 64),
                qmatmulCallTArgs(row), lane + "/" + row + "/Q8_0 N=3 K=64/204 bytes");
    }

    // ---- 8. a quantize input is read as its logical C-order stream whatever its layout ---------------------------------

    /**
     * Holds {@code input} on the CPU MLIR lane, pinned before its first, compiling call
     * ({@link LaneUnderTest#pinBeforeFirstCompile}: no other backend's admission decides the case). The first call's
     * bits, and the bits of the run after the lane was selected for the plan, are native's bits for
     * {@code input.dup('c')} -- the same values laid out dense in C order -- and selecting the lane is not refused.
     * Native quantizes the input's logical C-order stream whatever its layout ({@code quantizeImpl} converts a
     * non-FLOAT32 input straight into a C-order FLOAT32 array, and {@code helpers::ggmlQuantize} reads a FLOAT32 input
     * through one dense C-order copy when its buffer is not dense in C order), and the row reads the operand as
     * {@code LOGICAL_STREAM}, so the central placement places a stepped, offset, permuted or F-order input. The plan is a
     * single-op DSP graph over one placeholder fed {@code input} with its own layout.
     */
    private static void assertQuantizeInputTakenAsItsCOrderStream(String row, INDArray input, String context) {
        final LaneUnderTest lane = LaneUnderTest.CPU_MLIR;
        final INDArray[] expected = nativeOutputs(row, new INDArray[] {input.dup('c')}, new long[0], new double[0]);

        final boolean previousDsp = InferenceSession.isDynamicShapePlanEnabled();
        final Runnable restoreEnvironment = lane.applyEnvironment();
        try (SameDiff sd = SameDiff.create()) {
            InferenceSession.setDynamicShapePlanEnabled(true);
            final SDVariable variable = sd.placeHolder("in0", input.dataType(), input.shape());
            final DynamicCustomOp graphOp =
                    new DynamicCustomOp(row, sd, new SDVariable[] {variable}, false) {
                        @Override
                        public List<DataType> calculateOutputDataTypes(List<DataType> inputTypes) {
                            return Arrays.asList(expected[0].dataType());
                        }

                        @Override
                        public int getNumOutputs() {
                            return 1;
                        }
                    };
            final String output = graphOp.outputVariables()[0].name();
            sd.setGraphExecutionMode(lane.mode);
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);
            final Map<String, INDArray> feeds = new LinkedHashMap<>();
            feeds.put(variable.name(), input);
            try (LaneUnderTest.LanePin pin = lane.pinBeforeFirstCompile(sd, context)) {
                final INDArray first;
                try {
                    first = sd.output(feeds, output).get(output).dup();
                } catch (RuntimeException failure) {
                    throw pin.attributed(failure, LaneUnderTest.declarableRoutingKey(row), context);
                }
                KernelCatalogComparison.assertBitExact(context + " first call", expected[0], first);
                final List<String> declines = lane.selectForPlan(sd.dsp(), context);
                assertTrue(declines.isEmpty(),
                        context + ": the lane declined an input native reads as its C-order stream: " + declines);
                KernelCatalogComparison.assertBitExact(context + " lane run", expected[0],
                        DspPlanCompilation.executeUntilLaneExecuted(sd.dsp(),
                                () -> sd.output(feeds, output).get(output).dup(), context));
            }
        } finally {
            restoreEnvironment.run();
            InferenceSession.setDynamicShapePlanEnabled(previousDsp);
        }
    }

    // ---- 9. every layout and float storage of a quantize input is its logical C-order stream ---------------------------

    private static final String[] QUANTIZE_LAYOUTS = {"padded-rows-view", "offset-padded-view", "strided-vector",
            "f-order", "permuted", "f-char-c-strides", "c-char-f-strides"};

    private static double[] curatedQuantizeValues(String row) {
        return "quantize_q4_0".equals(row) ? q4_0Values() : q8_0Values();
    }

    /** A value no layout control may be read as data: nonzero, an integer below 16, so exact in every float storage. */
    private static double quantizeLayoutFiller(int position) {
        return 11.0 + (position % 5);
    }

    /**
     * The 128 {@code values} (four blocks of 32) as a quantize input stored as {@code dtype} with the layout named by
     * {@code layout}; every layout holds the same logical values, so native's bytes for the dense C-order array of them
     * are the reference. Every element a padded or strided parent holds beyond the values is {@link
     * #quantizeLayoutFiller}, so a read of memory where the logical stream is meant (or the reverse) quantizes other
     * bytes. Each control asserts the shape, strides and order char it claims, so a harness that dense-copied its feed
     * or an array factory that derived another char fails here instead of passing for the wrong reason.
     */
    private static INDArray quantizeLayoutInput(String layout, DataType dtype, double[] values) {
        assertEquals(128, values.length, "a quantize layout input is four blocks of 32");
        switch (layout) {
            case "padded-rows-view": {
                final double[] parent = new double[4 * 64];
                for (int row = 0; row < 4; ++row)
                    for (int column = 0; column < 64; ++column)
                        parent[row * 64 + column] =
                                column < 32 ? values[row * 32 + column] : quantizeLayoutFiller(row * 64 + column);
                final INDArray view = Nd4j.createFromArray(parent).castTo(dtype).reshape('c', 4, 64)
                        .get(NDArrayIndex.all(), NDArrayIndex.interval(0, 32));
                assertArrayEquals(new long[] {4, 32}, view.shape(), "the control is a [4, 32] view");
                assertArrayEquals(new long[] {64, 1}, view.stride(), "the control's rows are padded to 64 elements");
                assertEquals('c', view.ordering(), "the control's order char is 'c': its strides decrease");
                return view;
            }
            case "offset-padded-view": {
                // Columns 16 .. 47 of a [4, 64] parent: the view starts 16 elements into the buffer and every row is
                // padded on both sides.
                final double[] parent = new double[4 * 64];
                for (int row = 0; row < 4; ++row)
                    for (int column = 0; column < 64; ++column)
                        parent[row * 64 + column] = column >= 16 && column < 48
                                ? values[row * 32 + column - 16] : quantizeLayoutFiller(row * 64 + column);
                final INDArray view = Nd4j.createFromArray(parent).castTo(dtype).reshape('c', 4, 64)
                        .get(NDArrayIndex.all(), NDArrayIndex.interval(16, 48));
                assertArrayEquals(new long[] {4, 32}, view.shape(), "the control is a [4, 32] view");
                assertArrayEquals(new long[] {64, 1}, view.stride(), "the control's rows are padded to 64 elements");
                assertEquals(16L, view.offset(), "the control starts 16 elements into its parent");
                return view;
            }
            case "permuted": {
                // A [32, 4] C-order array holding the transpose, permuted back to [4, 32]: element [i][j] at i + 4 * j.
                final double[] memory = new double[values.length];
                for (int i = 0; i < 4; ++i)
                    for (int j = 0; j < 32; ++j) memory[j * 4 + i] = values[i * 32 + j];
                final INDArray input = Nd4j.createFromArray(memory).castTo(dtype).reshape('c', 32, 4).permute(1, 0);
                assertArrayEquals(new long[] {4, 32}, input.shape(), "the control is a [4, 32] permutation");
                assertArrayEquals(new long[] {1, 4}, input.stride(), "the control's strides are the transpose's");
                return input;
            }
            case "strided-vector": {
                final double[] parent = new double[2 * values.length];
                for (int i = 0; i < values.length; ++i) {
                    parent[2 * i] = values[i];
                    parent[2 * i + 1] = quantizeLayoutFiller(i);
                }
                final INDArray view = Nd4j.create(Nd4j.createFromArray(parent).castTo(dtype).data(),
                        new long[] {values.length}, new long[] {2}, 0, 'c', true);
                assertArrayEquals(new long[] {values.length}, view.shape(), "the control is a [128] vector");
                assertArrayEquals(new long[] {2}, view.stride(), "the control reads every other element of its parent");
                return view;
            }
            case "f-order": {
                final INDArray input = Nd4j.createFromArray(values).castTo(dtype).reshape('c', 4, 32).dup('f');
                assertArrayEquals(new long[] {1, 4}, input.stride(), "the control is an F-order [4, 32] array");
                assertEquals('f', input.ordering(), "the control's order char is 'f'");
                return input;
            }
            case "f-char-c-strides": {
                final INDArray dense = Nd4j.createFromArray(values).castTo(dtype).reshape('c', 4, 32).dup('c');
                final INDArray input = Nd4j.create(dense.data(), new long[] {4, 32}, new long[] {32, 1}, 0, 'f', true);
                assertArrayEquals(new long[] {32, 1}, input.stride(), "the control's strides are dense in C order");
                assertEquals('f', input.ordering(), "the control's order char is 'f' whatever its strides are");
                return input;
            }
            case "c-char-f-strides": {
                // The logical [4, 32] array of the values, laid out in F-order memory (element [i][j] at i + 4 * j)
                // and stamped 'c': what a C++ sub-array view of an F-order parent is.
                final double[] memory = new double[values.length];
                for (int i = 0; i < 4; ++i)
                    for (int j = 0; j < 32; ++j) memory[i + 4 * j] = values[i * 32 + j];
                final INDArray input = Nd4j.create(Nd4j.createFromArray(memory).castTo(dtype).data(),
                        new long[] {4, 32}, new long[] {1, 4}, 0, 'c', true);
                assertArrayEquals(new long[] {1, 4}, input.stride(), "the control's strides are F-order memory's");
                assertEquals('c', input.ordering(), "the control's order char is 'c' whatever its strides are");
                return input;
            }
            default:
                throw new IllegalArgumentException("unknown quantize layout " + layout);
        }
    }

    static Stream<Arguments> nativeQuantizeLayoutCases() {
        final List<Arguments> cases = new ArrayList<>();
        for (String row : Arrays.asList("quantize_q4_0", "quantize_q8_0"))
            for (DataType dtype : FLOATS)
                for (String layout : QUANTIZE_LAYOUTS) cases.add(Arguments.of(row, dtype, layout));
        return cases.stream();
    }

    /**
     * Native itself, no lane involved: for every layout and float storage its bytes equal its bytes for the same values
     * laid out dense in C order, and for {@code input.dup('c')}. Native quantizes the input's logical C-order stream
     * ({@code quantizeImpl} converts a non-FLOAT32 input straight into a C-order FLOAT32 array; {@code
     * helpers::ggmlQuantize} reads a FLOAT32 input whose buffer is not dense in C order through one dense C-order copy),
     * so a read of raw memory where the stream is meant -- the filler of a padded or strided parent, F-order memory, a
     * copy dense in the input's own order char -- quantizes other bytes and fails here.
     */
    @ParameterizedTest(name = "{0}/{1}/{2}")
    @MethodSource("nativeQuantizeLayoutCases")
    void nativeQuantizesTheLogicalCOrderStreamOfEveryLayout(String row, DataType dtype, String layout) {
        final double[] values = curatedQuantizeValues(row);
        final int[] cOrderStream = nativeQuantizedBytes(row, Nd4j.createFromArray(values).castTo(dtype));
        final INDArray input = quantizeLayoutInput(layout, dtype, values);
        final String context = row + "/" + dtype + "/" + layout;
        assertArrayEquals(cOrderStream, nativeQuantizedBytes(row, input),
                context + ": native quantizes the input's logical C-order stream");
        assertArrayEquals(cOrderStream, nativeQuantizedBytes(row, input.dup('c')),
                context + ": input.dup('c') holds the same C-order stream");
    }

    static Stream<Arguments> laneQuantizeLayoutCases() {
        final List<Arguments> cases = new ArrayList<>();
        for (LaneUnderTest lane : LANES)
            for (String row : Arrays.asList("quantize_q4_0", "quantize_q8_0"))
                for (DataType dtype : FLOATS)
                    for (String layout : QUANTIZE_LAYOUTS) cases.add(Arguments.of(lane, row, dtype, layout));
        return cases.stream();
    }

    /**
     * Every layout of every float storage is taken: the row reads the operand as {@code LOGICAL_STREAM}, the placement
     * presents the input's C-order stream and the dispatcher restates each gather over the input's own axes, so the lane
     * addresses the real strides (padded rows, a view offset, every other element, F-order and permuted memory, an order
     * char that disagrees with the strides) and equals native's bits.
     */
    @ParameterizedTest(name = "{0}/{1}/{2}/{3}")
    @MethodSource("laneQuantizeLayoutCases")
    void aQuantizeInputOfEveryLayoutIsTakenBitForBit(LaneUnderTest lane, String row, DataType dtype, String layout) {
        assumeLaneTakes(lane, row, dtype);
        final INDArray input = quantizeLayoutInput(layout, dtype, curatedQuantizeValues(row));
        assertLaneMatchesNative(lane, row, new INDArray[] {input}, new long[0], new double[0],
                lane + "/" + row + "/" + dtype + "/" + layout);
    }

    /**
     * The same matrix on the CPU MLIR lane pinned before its first compiling call
     * ({@link #assertQuantizeInputTakenAsItsCOrderStream}): both runs equal native's bits for {@code input.dup('c')}
     * and selecting the lane for the plan declines nothing.
     */
    @ParameterizedTest(name = "{0}/{1}/{2}")
    @MethodSource("nativeQuantizeLayoutCases")
    void aQuantizeInputOfEveryLayoutIsTakenOnThePinnedCpuMlirLane(String row, DataType dtype, String layout) {
        final LaneUnderTest lane = LaneUnderTest.CPU_MLIR;
        assumeLaneTakes(lane, row, dtype);
        assertQuantizeInputTakenAsItsCOrderStream(row, quantizeLayoutInput(layout, dtype, curatedQuantizeValues(row)),
                lane + "/" + row + "/" + dtype + "/" + layout);
    }

    // ---- 9b. native GGML ops address views through their strides --------------------------------------------------

    /**
     * A caller-provided quantize output that is not dense (every other byte of a UINT8 parent) receives exactly the
     * bytes a dense output gets, at its own strides: native writes the packed blocks densely and assigns them into the
     * output, so the parent's interleaved bytes keep their marker.
     */
    @ParameterizedTest(name = "{0}")
    @ValueSource(strings = {"quantize_q4_0", "quantize_q8_0"})
    void nativeQuantizeWritesACallerOutputViewThroughItsStrides(String row) {
        final INDArray input = Nd4j.createFromArray(toFloats(curatedQuantizeValues(row)));
        final int[] expected = nativeQuantizedBytes(row, input);
        final int marker = 0xA5;
        final int[] parentValues = new int[2 * expected.length];
        Arrays.fill(parentValues, marker);
        final INDArray parent = Nd4j.createFromArray(parentValues).castTo(DataType.UINT8);
        final INDArray outputView = Nd4j.create(parent.data(), new long[] {expected.length}, new long[] {2}, 0, 'c', true);
        assertArrayEquals(new long[] {2}, outputView.stride(), "the control output writes every other parent byte");
        final boolean previousHelpers = Nd4j.getEnvironment().helpersAllowed();
        Nd4j.getEnvironment().allowHelpers(false);
        try {
            Nd4j.exec(DynamicCustomOp.builder(row).addInputs(input).addOutputs(outputView).build());
        } finally {
            Nd4j.getEnvironment().allowHelpers(previousHelpers);
        }
        assertArrayEquals(expected, outputView.castTo(DataType.INT32).toIntVector(),
                row + ": the output view holds the dense output's bytes");
        final int[] parentAfter = parent.castTo(DataType.INT32).toIntVector();
        for (int i = 1; i < parentAfter.length; i += 2)
            assertEquals(marker, parentAfter[i], row + ": parent byte " + i + " lies between the view's elements");
    }

    static Stream<Arguments> qmatmulOperandLayoutCases() {
        final List<Arguments> cases = new ArrayList<>();
        for (String row : Arrays.asList("ggml_qmatmul", "ggml_qmatmul_lora"))
            for (DataType dtype : FLOATS)
                for (String layout : Arrays.asList("padded-rows-activations", "f-order-activations", "strided-weights"))
                    cases.add(Arguments.of(row, dtype, layout));
        return cases.stream();
    }

    /**
     * Native {@code ggml_qmatmul} / {@code ggml_qmatmul_lora} read the activations and the packed weights as their
     * logical C-order streams: a padded-row or F-order activations array, or packed weights that are every other byte
     * of a parent, give exactly the outputs of the same values laid out dense, at every float activation storage (the
     * ternary operands are exact in each). The fused kernels index {@code act[m * K + k]} and the weight bytes from the
     * first one, so a layout-blind read multiplies the parent's filler and fails here.
     */
    @ParameterizedTest(name = "{0}/{1}/{2}")
    @MethodSource("qmatmulOperandLayoutCases")
    void nativeQmatmulReadsItsOperandsAsTheirCOrderStreams(String row, DataType dtype, String layout) {
        final INDArray[] dense = qmatmulCallInputs(row, 4, 64, 6);
        for (int i = 0; i < dense.length; ++i)
            if (i != 1 && dtype != DataType.FLOAT) dense[i] = dense[i].castTo(dtype);
        final INDArray[] strided = dense.clone();
        final String context = row + "/" + dtype + "/" + layout;
        switch (layout) {
            case "padded-rows-activations": {
                final INDArray parent = Nd4j.create(dtype, 2, 128).assign(7.0);
                final INDArray view = parent.get(NDArrayIndex.all(), NDArrayIndex.interval(0, 64));
                view.assign(dense[0]);
                assertArrayEquals(new long[] {128, 1}, view.stride(), context + ": the control's rows are padded");
                strided[0] = view;
                break;
            }
            case "f-order-activations":
                strided[0] = dense[0].dup('f');
                assertArrayEquals(new long[] {1, 2}, strided[0].stride(), context + ": the control is F-order");
                break;
            case "strided-weights": {
                final int[] weightBytes = dense[1].castTo(DataType.INT32).toIntVector();
                final int[] parentBytes = new int[2 * weightBytes.length];
                for (int i = 0; i < weightBytes.length; ++i) {
                    parentBytes[2 * i] = weightBytes[i];
                    parentBytes[2 * i + 1] = 0x55;
                }
                final INDArray parent = Nd4j.createFromArray(parentBytes).castTo(DataType.INT8);
                strided[1] = Nd4j.create(parent.data(), new long[] {weightBytes.length}, new long[] {2}, 0, 'c', true);
                assertArrayEquals(new long[] {2}, strided[1].stride(), context + ": the control reads every other byte");
                break;
            }
            default:
                throw new IllegalArgumentException("unknown qmatmul layout " + layout);
        }
        final INDArray[] expected = nativeOutputs(row, dense, qmatmulCallIArgs(4, 64), qmatmulCallTArgs(row));
        final INDArray[] actual = nativeOutputs(row, strided, qmatmulCallIArgs(4, 64), qmatmulCallTArgs(row));
        assertEquals(expected.length, actual.length, context + ": output count");
        for (int i = 0; i < expected.length; ++i)
            KernelCatalogComparison.assertBitExact(context + " output " + i, expected[i], actual[i]);
    }

    // ---- 8. the quantized matmul at rank 3 and at every output storage native takes --------------------------------

    /** Native's forward kernels serve every GGML block format 0..22 (helpers::ggmlQMatMulBytesPerBlock). */
    private static final int[] QMATMUL_FORMATS = IntStream.range(0, FORMATS.length).toArray();
    private static final long RANK3_BATCH = 2;
    private static final long RANK3_SEQUENCE = 3;

    /** The four output storages ggml_qmatmul states in its outputDtype iArg (helpers::GgmlDequantOutputType). */
    private static final DataType[] QMATMUL_OUTPUTS = {DataType.FLOAT, DataType.FLOAT16, DataType.BFLOAT16,
            DataType.DOUBLE};

    /** {@code [B, S, k]} activations of both signs and varied magnitudes, in {@code dtype}. */
    private static INDArray rank3Activations(int format, DataType dtype, long seed) {
        final INDArray flat = varied(Math.toIntExact(RANK3_BATCH * RANK3_SEQUENCE), randomK(format), seed);
        final INDArray shaped = flat.reshape(RANK3_BATCH, RANK3_SEQUENCE, randomK(format));
        return dtype == DataType.FLOAT ? shaped : shaped.castTo(dtype);
    }

    static Stream<Arguments> qmatmulRank3Cases() {
        final List<Arguments> cases = new ArrayList<>();
        for (LaneUnderTest lane : LANES)
            for (int format : QMATMUL_FORMATS)
                for (DataType output : QMATMUL_OUTPUTS) cases.add(Arguments.of(lane, format, output));
        return cases.stream();
    }

    /**
     * ggml_qmatmul with rank-3 activations: native collapses the leading dims into M, runs the same contraction and
     * keeps the leading dims on the output (ggml_qmatmul.cpp:83-89). Every lane that takes the row at the output
     * storage must return native's output, bit for bit where native folds one serial chain per output element and
     * within {@link MatmulContractionBound} where its association is its own (the CUDA kernel, a vendor
     * contraction), exactly as the rank-2 random case above states it.
     */
    @ParameterizedTest(name = "{0}/ggml_qmatmul/rank3/format={1}/out={2}")
    @MethodSource("qmatmulRank3Cases")
    void quantizedMatmulOfRank3ActivationsMatchesNative(LaneUnderTest lane, int format, DataType output) {
        assumeLaneTakes(lane, "ggml_qmatmul", DataType.FLOAT, output);
        final int k = randomK(format);
        final INDArray activations = rank3Activations(format, DataType.FLOAT, 0xD0L + format);
        final INDArray weights = randomPackedWeights(format, RANDOM_N, k, 0xBEEF00L + format);
        final INDArray[] inputs = {activations, weights};
        final long[] iArgs = {format, RANDOM_N, k, outputCode(output)};
        final INDArray decoded = nativeOutputs("ggml_dequantize", new INDArray[] {weights},
                new long[] {format, outputCode(DataType.FLOAT), RANDOM_N, k}, new double[0])[0];
        final INDArray flat = activations.reshape(RANK3_BATCH * RANK3_SEQUENCE, k);
        final INDArray bound = MatmulContractionBound
                .bound(flat, decoded, false, true, false, 1.0, MatmulContractionBound.unitRoundoff(output))
                .reshape(RANK3_BATCH, RANK3_SEQUENCE, RANDOM_N);
        final boolean contractionBound = lane.tensorOpEmitsCovering("CONTRACT", DataType.FLOAT)
                || !nativeFoldsOneSerialChain() || output != DataType.FLOAT;
        final List<String> rowsRan = Arrays.asList("ggml_qmatmul", "ggml_dequantize", "matmul");
        final String context = lane + "/ggml_qmatmul/rank3/" + FORMATS[format] + "/out=" + output;
        withOwnGemm(() -> assertLaneMatchesNative(lane, "ggml_qmatmul", inputs, iArgs, new double[0], context,
                (label, expected, actual) -> {
                    assertArrayEquals(expected.shape(), actual.shape(), label + ": the output keeps the leading dims");
                    if (contractionBound) MatmulContractionBound.assertWithin(label, expected, actual, bound);
                    else KernelCatalogComparison.assertLaneMatchesNative(lane, rowsRan, label, expected, actual);
                }));
    }

    static Stream<Arguments> qmatmulBackwardRank3Cases() {
        final List<Arguments> cases = new ArrayList<>();
        for (LaneUnderTest lane : LANES)
            for (int format : QMATMUL_FORMATS)
                for (DataType activations : new DataType[] {DataType.FLOAT, DataType.DOUBLE})
                    cases.add(Arguments.of(lane, format, activations));
        return cases.stream();
    }

    /**
     * ggml_qmatmul_bp at rank 2 and rank 3 (gradOut of the activations' rank): the weights are decoded in the
     * DOUBLE_OR_FLOAT32 accumulator of the activations and the gradient (ggml_qmatmul.cpp:204-211), so a DOUBLE call
     * decodes in DOUBLE and not through float. The lane's gradient is native's, within the contraction bound.
     */
    @ParameterizedTest(name = "{0}/ggml_qmatmul_bp/format={1}/activations={2}")
    @MethodSource("qmatmulBackwardRank3Cases")
    void quantizedMatmulBackwardMatchesNativeAtRank2AndRank3(LaneUnderTest lane, int format, DataType activations) {
        assumeLaneTakes(lane, "ggml_qmatmul_bp", activations);
        final int k = randomK(format);
        final INDArray weights = randomPackedWeights(format, RANDOM_N, k, 0xBEEF00L + format);
        for (final boolean rank3 : new boolean[] {false, true}) {
            final INDArray x = rank3 ? rank3Activations(format, activations, 0xE0L + format)
                    : varied(RANDOM_M, k, 0xE0L + format).castTo(activations);
            final long[] gradShape = rank3 ? new long[] {RANK3_BATCH, RANK3_SEQUENCE, RANDOM_N}
                    : new long[] {RANDOM_M, RANDOM_N};
            long gradLength = 1;
            for (long extent : gradShape) gradLength *= extent;
            final INDArray grad = varied(1, Math.toIntExact(gradLength), 0xF0L + format).reshape(gradShape)
                    .castTo(activations);
            final INDArray[] inputs = {x, weights, grad};
            final long[] iArgs = {format, RANDOM_N, k};
            final String context = lane + "/ggml_qmatmul_bp/" + (rank3 ? "rank3" : "rank2") + "/" + FORMATS[format]
                    + "/" + activations;
            final INDArray decoded = nativeOutputs("ggml_dequantize", new INDArray[] {weights},
                    new long[] {format, outputCode(activations), RANDOM_N, k}, new double[0])[0];
            final INDArray gradFlat = grad.reshape(gradLength / RANDOM_N, RANDOM_N);
            final INDArray bound = MatmulContractionBound
                    .bound(gradFlat, decoded, false, false, false, 1.0, MatmulContractionBound.unitRoundoff(activations))
                    .reshape(x.shape());
            withOwnGemm(() -> assertLaneMatchesNative(lane, "ggml_qmatmul_bp", inputs, iArgs, new double[0], context,
                    (label, expected, actual) -> {
                        assertArrayEquals(expected.shape(), actual.shape(), label + ": dA has the activations' shape");
                        MatmulContractionBound.assertWithin(label, expected, actual, bound);
                    }));
        }
    }

    static Stream<Arguments> qmatmulRankDeclines() {
        final List<Arguments> cases = new ArrayList<>();
        for (String row : Arrays.asList("ggml_qmatmul", "ggml_qmatmul_bp"))
            for (int rank : new int[] {1, 4}) cases.add(Arguments.of(row, rank));
        return cases.stream();
    }

    /**
     * Native REQUIREs rank 2 or 3 activations (ggml_qmatmul.cpp:83-85, :195-200). The rank-3 alternative folds ANY
     * rank above its own, so a rank-1 or rank-4 call must be declined by the extent rule and native must raise its
     * own error: a lane that took the segment would compute where native raises.
     */
    @ParameterizedTest(name = "{0}/rank={1}")
    @MethodSource("qmatmulRankDeclines")
    void aQmatmulCallOfAnotherRankIsDeclinedAndNativeRaises(String row, int rank) {
        final LaneUnderTest lane = LaneUnderTest.CPU_MLIR;
        assumeLaneTakes(lane, row, DataType.FLOAT);
        final int format = 4;
        final int k = randomK(format);
        final long[] shape = rank == 1 ? new long[] {k} : new long[] {1, 1, 1, k};
        final INDArray x = Nd4j.createFromArray(new float[Math.toIntExact(k)]).reshape(shape);
        final INDArray weights = randomPackedWeights(format, RANDOM_N, k, 0xBEEF00L + format);
        final boolean backward = "ggml_qmatmul_bp".equals(row);
        final INDArray[] inputs = backward
                ? new INDArray[] {x, weights, Nd4j.createFromArray(new float[RANDOM_N]).reshape(
                        rank == 1 ? new long[] {RANDOM_N} : new long[] {1, 1, 1, RANDOM_N})}
                : new INDArray[] {x, weights};
        final long[] iArgs = backward ? new long[] {format, RANDOM_N, k}
                : new long[] {format, RANDOM_N, k, outputCode(DataType.FLOAT)};
        final List<String> declines = declinesOfLane(lane, row, inputs, iArgs, new double[0], DataType.FLOAT, true,
                lane + "/" + row + "/rank=" + rank, row + ": activations must be rank 2 or 3");
        assertFalse(declines.isEmpty(), lane + "/" + row + " must decline a rank-" + rank
                + " call native raises on, got no decline");
    }

    // ---- 9. kv_cache_dequantize at every rank, and the fp8 scale forms native takes --------------------------------

    /** Shapes of the codes' LEADING axes; the last axis is the row. {@code {}} is a rank-1 output: one row. */
    private static final long[][] KV_LEADING = {{}, {3}, {2, 3}, {2, 2, 2}};

    static Stream<Arguments> kvRankCases() {
        final List<Arguments> cases = new ArrayList<>();
        for (LaneUnderTest lane : LANES)
            for (long[] leading : KV_LEADING) {
                // INT8 = 0, FP8_E4M3 = 1, FP8_E5M2 = 2 hold one code byte per element; INT4 = 3 packs two per byte, so a
                // row of 7 elements ends on a half-used byte and a row of 8 on a whole one.
                for (int format = 0; format <= 2; ++format) cases.add(Arguments.of(lane, format, leading, 8));
                cases.add(Arguments.of(lane, 3, leading, 7));
                cases.add(Arguments.of(lane, 3, leading, 8));
            }
        return cases.stream();
    }

    /**
     * kv_cache_dequantize of every output rank >= 1 (llm_ops.cpp:1661-1757): rows run along the LAST axis, a row is one
     * C-order enumerated index of every other axis (a rank-1 output is one row), codes keep the output's rank and
     * leading dims, and there is exactly one scale per row. The lane must take the call and return native's bits.
     */
    @ParameterizedTest(name = "{0}/kv_cache_dequantize/format={1}/leading={2}/rowLen={3}")
    @MethodSource("kvRankCases")
    void kvCacheDequantizeOfEveryRankMatchesNativeBitForBit(LaneUnderTest lane, int format, long[] leading,
                                                            int rowLen) {
        assumeLaneTakes(lane, "kv_cache_dequantize", DataType.FLOAT);
        long rows = 1;
        for (long extent : leading) rows *= extent;
        final int codeBytes = format == 3 ? (rowLen + 1) / 2 : rowLen;
        final int[] codes = new int[Math.toIntExact(rows * codeBytes)];
        final Bytes random = new Bytes(0xCAC4E0L + format);
        for (int i = 0; i < codes.length; ++i) codes[i] = random.next();
        final long[] codeShape = Arrays.copyOf(leading, leading.length + 1);
        codeShape[leading.length] = codeBytes;
        final INDArray quantized = bytes(codes, DataType.UINT8).reshape(codeShape);
        final INDArray scales = Nd4j.createFromArray(Arrays.copyOf(KV_SCALES, Math.toIntExact(rows)));
        final long[] iArgs = format == 3 ? new long[] {format, rowLen} : new long[] {format};
        assertLaneMatchesNative(lane, "kv_cache_dequantize", new INDArray[] {quantized, scales}, iArgs,
                new double[0], lane + "/kv_cache_dequantize/format=" + format + "/rank=" + codeShape.length
                        + "/rowLen=" + rowLen);
    }

    static Stream<Arguments> fp8SingleScaleCases() {
        final List<Arguments> cases = new ArrayList<>();
        for (LaneUnderTest lane : LANES)
            for (int fp8Format = 0; fp8Format <= 1; ++fp8Format)
                for (long[] scaleShape : new long[][] {{1}, {}, {1, 1}}) cases.add(Arguments.of(lane, fp8Format,
                        scaleShape));
        return cases.stream();
    }

    /**
     * fp8_dequantize with ONE scale for every row (fp8_dequantize.cpp:49-71): a scales array of length 1 and any rank,
     * rank 0 included, scales all {@code numTokens} rows, where the vector form carries one per row.
     */
    @ParameterizedTest(name = "{0}/fp8_dequantize/single-scale/fp8Format={1}/scales={2}")
    @MethodSource("fp8SingleScaleCases")
    void fp8DequantizeWithOneScaleMatchesNativeBitForBit(LaneUnderTest lane, int fp8Format, long[] scaleShape) {
        assumeLaneTakes(lane, "fp8_dequantize", DataType.FLOAT);
        final int[] codes = new int[256];
        for (int i = 0; i < codes.length; ++i) codes[i] = (byte) i;
        final INDArray quantized = Nd4j.createFromArray(codes).castTo(DataType.INT8).reshape(4, 64);
        final INDArray scale = Nd4j.createFromArray(new float[] {0.3f}).reshape(scaleShape);
        assertLaneMatchesNative(lane, "fp8_dequantize", new INDArray[] {quantized, scale}, new long[] {0, fp8Format},
                new double[0], lane + "/fp8_dequantize/single-scale/fp8Format=" + fp8Format + "/scales="
                        + Arrays.toString(scaleShape));
    }

    /**
     * fp8_dequantize reads numTokens scales through the stride of the ONE axis longer than 1; a scales array with two
     * long axes ({@code [2, 2]} for four tokens) makes native throw "the scales must be a vector". The lane must decline
     * it (the extent rule) so native raises, instead of computing where native raises.
     */
    @Test
    void fp8DequantizeWithScalesOfTwoLongAxesIsDeclinedAndNativeRaises() {
        final LaneUnderTest lane = LaneUnderTest.CPU_MLIR;
        assumeLaneTakes(lane, "fp8_dequantize", DataType.FLOAT);
        final int[] codes = new int[256];
        for (int i = 0; i < codes.length; ++i) codes[i] = (byte) i;
        final INDArray quantized = Nd4j.createFromArray(codes).castTo(DataType.INT8).reshape(4, 64);
        final INDArray scales = Nd4j.createFromArray(new float[] {1.0f, -0.5f, 0.3f, 2.0f}).reshape(2, 2);
        final List<String> declines = declinesOfLane(lane, "fp8_dequantize", new INDArray[] {quantized, scales},
                new long[] {0, 0}, new double[0], DataType.FLOAT, true, lane + "/fp8_dequantize/scales=[2,2]",
                "the scales must be a vector (one axis longer than 1)");
        assertFalse(declines.isEmpty(), lane + "/fp8_dequantize must decline a [2,2] scales array for four tokens");
    }
}
