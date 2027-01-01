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

package org.eclipse.deeplearning4j.llm.generation;

import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.factory.Nd4j;

import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.channels.FileChannel;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardOpenOption;
import java.util.Arrays;
import java.util.LinkedHashMap;
import java.util.Map;

/**
 * Streaming external Engram table reader + rolling-XOR n-gram hasher for Tencent Hy4.1-Flash
 * ({@code Hy4.1-flash-Engram-BF16.gguf}, 126.7 GB) and DeepSeek-V4.1 external Engram shards.
 *
 * <p>Matches {@code Strata/engine/src/hy4flash_gguf/engram.cpp} ({@code engram_row_ids}) bit-for-bit:
 * hashes each token and its {@code ngramSize - 1} predecessors with unsigned 64-bit wrapping
 * multiplication and XOR folding across {@code (ngramSize - 1) * headsPerNgram} columns, then reads
 * only the required rows via positioned {@link FileChannel#read(ByteBuffer, long)} backed by a
 * bounded LRU row cache so a 126.7 GB BF16 table never loads into RAM or VRAM.</p>
 */
public final class ExternalEngramTableStore implements AutoCloseable {

    /** GGML nonlinear 4-bit lookup table ({@code kvalues_iq4nl} in {@code GgmlCodebooks.h}). */
    static final int[] KVALUES_IQ4_NL = {
            -127, -104, -83, -65, -49, -35, -22, -10,
            1, 13, 25, 38, 53, 69, 89, 113
    };
    /** GGML {@code IQ4_NL} block geometry: 32 elements encoded as 2-byte FP16 scale + 16 packed nibble bytes. */
    public static final int IQ4_NL_BLOCK_ELEMENTS = 32;
    public static final int IQ4_NL_BLOCK_BYTES = 18;
    /** GGML type ID for {@code GGML_TYPE_IQ4_NL} in GGUF tensor headers. */
    public static final int GGML_TYPE_IQ4_NL = 20;
    /** OCP MXFP8 block geometry (Basalt PR #5574, type 43): 32 elements = 1 UE8M0 scale + 32 signed E4M3FN bytes. */
    public static final int MXFP8_BLOCK_ELEMENTS = 32;
    public static final int MXFP8_BLOCK_BYTES = 33;
    /** Basalt GGML type ID for {@code GGML_TYPE_MXFP8} (33 B = 1 UE8M0 + 32 E4M3FN). */
    public static final int GGML_TYPE_MXFP8 = 43;
    /** {@code KVQuantFormat::MXFP8} format code for native {@code kv_cache_dequantize}. */
    public static final int KV_DEQUANT_FORMAT_MXFP8 = 5;

    /** Row storage encoding in the external Engram payload. */
    public enum RowEncoding {
        BF16(2, 1),
        F16(2, 1),
        F32(4, 1),
        /** Strata v0.2.47 ({@code 8a84bdd661}): 33.2 GiB IQ4_NL external Engram (-85 GiB vs BF16). */
        IQ4_NL(IQ4_NL_BLOCK_BYTES, IQ4_NL_BLOCK_ELEMENTS),
        /** Basalt PR #5574 (type 43): OCP MXFP8 (33 B/32 elems = 1.03125 B/elem, 3.88x smaller PCIe upload vs FP32). */
        MXFP8(MXFP8_BLOCK_BYTES, MXFP8_BLOCK_ELEMENTS);

        private final int bytesPerBlock;
        private final int elemsPerBlock;

        RowEncoding(int bytesPerBlock, int elemsPerBlock) {
            this.bytesPerBlock = bytesPerBlock;
            this.elemsPerBlock = elemsPerBlock;
        }

        public int rowBytes(int headDim) {
            if (headDim <= 0 || (headDim % elemsPerBlock) != 0) {
                throw new IllegalArgumentException(
                        "headDim (" + headDim + ") must be a positive multiple of " + elemsPerBlock + " for " + this);
            }
            return Math.multiplyExact(headDim / elemsPerBlock, bytesPerBlock);
        }

        /** Map a GGUF tensor type ID to its {@link RowEncoding}. */
        public static RowEncoding fromGgmlType(int ggmlType) {
            switch (ggmlType) {
                case 0:
                    return F32;
                case 1:
                    return F16;
                case GGML_TYPE_IQ4_NL:
                    return IQ4_NL;
                case 30:
                    return BF16;
                case GGML_TYPE_MXFP8:
                    return MXFP8;
                default:
                    throw new IllegalArgumentException("Unsupported external Engram GGML tensor type: " + ggmlType);
            }
        }

        /** Infer default {@link RowEncoding} from an external Engram filename. */
        public static RowEncoding inferFromPath(Path path) {
            if (path == null || path.getFileName() == null) {
                return BF16;
            }
            String lower = path.getFileName().toString().toLowerCase();
            if (lower.contains("mxfp8")) {
                return MXFP8;
            }
            if (lower.contains("iq4_nl") || lower.contains("iq4nl")) {
                return IQ4_NL;
            }
            if (lower.contains("f16") && !lower.contains("bf16")) {
                return F16;
            }
            if (lower.contains("f32") || lower.contains("fp32")) {
                return F32;
            }
            return BF16;
        }
    }

    /** Per-table n-gram hashing parameters decoded from {@code hy_v4_flash.ple.*} metadata. */
    public static final class HashParams {
        public final int ngramSize;
        public final int headsPerNgram;
        public final int columns;
        public final long padTokenId;
        public final long[] multipliers;
        public final long[] primes;
        public final long[] offsets;
        public final int[] tokenMap; // optional |vocab| -> compressed id map (null = identity)

        public HashParams(int ngramSize, int headsPerNgram, long padTokenId,
                          long[] multipliers, long[] primes, long[] offsets, int[] tokenMap) {
            if (ngramSize < 2 || headsPerNgram < 1) {
                throw new IllegalArgumentException("ngramSize must be >= 2 and headsPerNgram >= 1");
            }
            this.ngramSize = ngramSize;
            this.headsPerNgram = headsPerNgram;
            this.columns = (ngramSize - 1) * headsPerNgram;
            this.padTokenId = padTokenId;
            if (multipliers == null || multipliers.length != ngramSize) {
                throw new IllegalArgumentException("Expected " + ngramSize + " multipliers");
            }
            if (primes == null || primes.length != columns || offsets == null || offsets.length != columns) {
                throw new IllegalArgumentException("Expected " + columns + " primes and offsets");
            }
            for (long p : primes) {
                if (p <= 0) {
                    throw new IllegalArgumentException("Engram bucket prime must be positive, got " + p);
                }
            }
            this.multipliers = Arrays.copyOf(multipliers, multipliers.length);
            this.primes = Arrays.copyOf(primes, primes.length);
            this.offsets = Arrays.copyOf(offsets, offsets.length);
            this.tokenMap = tokenMap != null ? Arrays.copyOf(tokenMap, tokenMap.length) : null;
        }
    }

    private final FileChannel channel;
    private final long payloadBaseOffset;
    private final long totalRows;
    private final int headDim;
    private final RowEncoding encoding;
    private final int rowBytes;
    private final int maxCachedRows;
    private final Map<Long, float[]> rowCache;

    public ExternalEngramTableStore(Path filePath, long payloadBaseOffset, long totalRows,
                                    int headDim, RowEncoding encoding, int maxCachedRows) throws IOException {
        if (filePath == null || !Files.isRegularFile(filePath)) {
            throw new IllegalArgumentException("Engram file does not exist: " + filePath);
        }
        if (payloadBaseOffset < 0 || totalRows <= 0 || headDim <= 0) {
            throw new IllegalArgumentException("Invalid Engram table geometry");
        }
        this.channel = FileChannel.open(filePath, StandardOpenOption.READ);
        this.payloadBaseOffset = payloadBaseOffset;
        this.totalRows = totalRows;
        this.headDim = headDim;
        this.encoding = encoding;
        this.rowBytes = encoding.rowBytes(headDim);
        this.maxCachedRows = Math.max(64, maxCachedRows);
        this.rowCache = new LinkedHashMap<>(Math.min(1024, this.maxCachedRows), 0.75f, true) {
            @Override
            protected boolean removeEldestEntry(Map.Entry<Long, float[]> eldest) {
                return size() > ExternalEngramTableStore.this.maxCachedRows;
            }
        };
    }

    /**
     * Resolve external Engram path: returns {@code explicitPath} if non-null/exists, else probes
     * sibling {@code Hy4.1-flash-Engram-BF16.gguf} or {@code ngram.gguf} next to {@code modelPath}.
     */
    public static Path resolveExternalEngramPath(Path modelPath, Path explicitPath) {
        if (explicitPath != null && Files.isRegularFile(explicitPath)) {
            return explicitPath;
        }
        if (modelPath == null || modelPath.getParent() == null) {
            return null;
        }
        Path dir = modelPath.getParent();
        for (String candidate : new String[]{
                "Hy4.1-flash-Engram-MXFP8.gguf",
                "Hy4.1-flash-Engram-IQ4_NL.gguf",
                "Hy4.1-flash-Engram-BF16.gguf",
                "ngram.gguf"}) {
            Path p = dir.resolve(candidate);
            if (Files.isRegularFile(p)) {
                return p;
            }
        }
        return null;
    }

    /**
     * Compute global Engram row IDs {@code [nTok * columns]} matching {@code Strata/engram.cpp::engram_row_ids}.
     *
     * @param params per-table hash parameters
     * @param tokens token IDs of length {@code nTok}
     * @param prev   optional {@code ngramSize - 1} oldest-first predecessor tokens before {@code tokens[0]}
     *               (for single-token decode steps); may be {@code null} for cold prefill from position 0
     */
    public static long[] computeRowIds(HashParams params, int[] tokens, int[] prev) {
        final int nTok = tokens.length;
        final int nPrev = params.ngramSize - 1;
        final long mappedPad = mapToken(params, params.padTokenId);
        final long[] ids = new long[nTok * params.columns];
        final long[] window = new long[params.ngramSize];

        for (int i = 0; i < nTok; i++) {
            long cur = mapToken(params, tokens[i]);
            window[0] = cur < 0 ? mappedPad : cur;
            for (int s = 1; s < params.ngramSize; s++) {
                long pred;
                int srcIdx = i - s;
                if (srcIdx >= 0) {
                    pred = mapToken(params, tokens[srcIdx]);
                } else if (prev != null && (nPrev + srcIdx) >= 0 && (nPrev + srcIdx) < prev.length) {
                    pred = mapToken(params, prev[nPrev + srcIdx]);
                } else {
                    pred = -1L;
                }
                window[s] = pred < 0 ? mappedPad : pred;
            }

            long rolling = window[0] * params.multipliers[0];
            for (int o = 1; o < params.ngramSize; o++) {
                rolling ^= window[o] * params.multipliers[o];
                for (int h = 0; h < params.headsPerNgram; h++) {
                    int col = (o - 1) * params.headsPerNgram + h;
                    long bucket = Long.remainderUnsigned(rolling, params.primes[col]);
                    ids[i * params.columns + col] = bucket + params.offsets[col];
                }
            }
        }
        return ids;
    }

    private static long mapToken(HashParams params, long rawToken) {
        if (rawToken < 0) {
            return -1L;
        }
        if (params.tokenMap == null) {
            return rawToken;
        }
        return rawToken < params.tokenMap.length ? params.tokenMap[(int) rawToken] : -1L;
    }

    /**
     * Stream and decode all Engram rows for {@code tokens}, returning a {@code [1, nTok, columns * headDim]}
     * tensor in {@code targetDtype} directly consumable by {@code Hy4FlashArchitecture}'s {@code engram_embd.<layer>}.
     *
     * <p>For {@link RowEncoding#MXFP8} (Basalt PR #5574), gathers the raw compact {@code 33 B / 32 elems}
     * bytes (3.88x smaller than FP32) and invokes native {@code kv_cache_dequantize(format=5)} directly
     * on the active ND4J backend (CUDA GPU or CPU) into {@code targetDtype}, avoiding CPU FP32 expansion
     * and full FP32 PCIe upload.</p>
     */
    public INDArray gatherForTokens(HashParams params, int[] tokens, int[] prev, DataType targetDtype)
            throws IOException {
        long[] rowIds = computeRowIds(params, tokens, prev);
        int nTok = tokens.length;
        int width = params.columns * headDim;
        DataType outDtype = (targetDtype != null) ? targetDtype : DataType.FLOAT;
        if (encoding == RowEncoding.MXFP8 && nTok > 0) {
            return gatherMxfp8Native(rowIds, nTok, params.columns, outDtype);
        }
        float[] flat = new float[nTok * width];
        for (int i = 0; i < nTok; i++) {
            for (int col = 0; col < params.columns; col++) {
                long rowId = rowIds[i * params.columns + col];
                float[] row = readRow(rowId);
                System.arraycopy(row, 0, flat, i * width + col * headDim, headDim);
            }
        }
        INDArray arr = Nd4j.create(flat, new long[]{1, nTok, width}, 'c');
        if (outDtype != DataType.FLOAT) {
            INDArray cast = arr.castTo(outDtype);
            arr.close();
            return cast;
        }
        return arr;
    }

    /**
     * Gather raw MXFP8 rows into a compact {@code UINT8 [totalRowLookups, rowBytes]} buffer and run
     * native {@code kv_cache_dequantize(format=5)} directly on the active backend (GPU/CPU) into
     * {@code targetDtype}, matching Basalt PR #5574 {@code engram_dequant_mxfp8_f32}.
     */
    private synchronized INDArray gatherMxfp8Native(long[] rowIds, int nTok, int columns, DataType targetDtype)
            throws IOException {
        int totalLookups = nTok * columns;
        byte[] raw = new byte[Math.multiplyExact(totalLookups, rowBytes)];
        ByteBuffer buf = ByteBuffer.wrap(raw);
        for (int idx = 0; idx < totalLookups; idx++) {
            long rowId = rowIds[idx];
            if (rowId < 0 || rowId >= totalRows) {
                throw new IllegalArgumentException("Engram rowId " + rowId + " out of bounds [0, " + totalRows + ")");
            }
            int dstOffset = idx * rowBytes;
            buf.limit(dstOffset + rowBytes);
            buf.position(dstOffset);
            long pos = payloadBaseOffset + Math.multiplyExact(rowId, (long) rowBytes);
            while (buf.hasRemaining()) {
                int read = channel.read(buf, pos);
                if (read < 0) {
                    throw new IOException("Unexpected EOF reading MXFP8 Engram row " + rowId + " at byte offset " + pos);
                }
                pos += read;
            }
        }
        INDArray rawTensor = Nd4j.create(raw, new long[]{totalLookups, rowBytes}, DataType.UINT8);
        INDArray unitScales = Nd4j.ones(DataType.FLOAT, totalLookups);
        INDArray decoded = Nd4j.create(targetDtype, new long[]{totalLookups, headDim}, 'c');
        try {
            DynamicCustomOp dequant = DynamicCustomOp.builder("kv_cache_dequantize")
                    .addInputs(rawTensor, unitScales)
                    .addOutputs(decoded)
                    .addIntegerArguments(KV_DEQUANT_FORMAT_MXFP8, headDim)
                    .build();
            Nd4j.getExecutioner().exec(dequant);
            INDArray reshaped = decoded.reshape('c', 1, nTok, (long) columns * headDim).dup('c');
            decoded.close();
            return reshaped;
        } finally {
            rawTensor.close();
            unitScales.close();
        }
    }

    /** Read one row (with LRU caching) via positioned pread without loading the full table. */
    public synchronized float[] readRow(long rowId) throws IOException {
        if (rowId < 0 || rowId >= totalRows) {
            throw new IllegalArgumentException("Engram rowId " + rowId + " out of bounds [0, " + totalRows + ")");
        }
        float[] cached = rowCache.get(rowId);
        if (cached != null) {
            return cached;
        }
        ByteBuffer buf = ByteBuffer.allocate(rowBytes).order(ByteOrder.LITTLE_ENDIAN);
        long pos = payloadBaseOffset + Math.multiplyExact(rowId, (long) rowBytes);
        while (buf.hasRemaining()) {
            int read = channel.read(buf, pos);
            if (read < 0) {
                throw new IOException("Unexpected EOF reading Engram row " + rowId + " at byte offset " + pos);
            }
            pos += read;
        }
        buf.flip();
        float[] decoded = new float[headDim];
        if (encoding == RowEncoding.BF16) {
            for (int d = 0; d < headDim; d++) {
                int bf16 = buf.getShort() & 0xFFFF;
                decoded[d] = Float.intBitsToFloat(bf16 << 16);
            }
        } else if (encoding == RowEncoding.F16) {
            for (int d = 0; d < headDim; d++) {
                decoded[d] = halfBitsToFloat(buf.getShort() & 0xFFFF);
            }
        } else if (encoding == RowEncoding.IQ4_NL) {
            decodeIq4NlRow(buf, decoded, headDim);
        } else if (encoding == RowEncoding.MXFP8) {
            decodeMxfp8Row(buf, decoded, headDim);
        } else {
            for (int d = 0; d < headDim; d++) {
                decoded[d] = buf.getFloat();
            }
        }
        rowCache.put(rowId, decoded);
        return decoded;
    }

    /**
     * Decode one OCP MXFP8 row (Basalt PR #5574, type 43): each 32-element block stores 1 UE8M0
     * shared-exponent byte followed by 32 signed FP8 E4M3FN element bytes (33 bytes/block).
     */
    public static void decodeMxfp8Row(ByteBuffer buf, float[] out, int headDim) {
        int numBlocks = headDim / MXFP8_BLOCK_ELEMENTS;
        for (int b = 0; b < numBlocks; b++) {
            float blockScale = decodeUe8m0Scale(buf.get() & 0xFF);
            int base = b * MXFP8_BLOCK_ELEMENTS;
            for (int j = 0; j < MXFP8_BLOCK_ELEMENTS; j++) {
                out[base + j] = decodeSignedE4m3fn(buf.get() & 0xFF) * blockScale;
            }
        }
    }

    /** OCP MXFP8 UE8M0 shared-exponent scale: 0xFF -> NaN, 0 -> 2^-127, 1..254 -> 2^(e - 127). */
    public static float decodeUe8m0Scale(int e) {
        int ue = e & 0xFF;
        if (ue == 0xFF) {
            return Float.NaN;
        }
        int bits = (ue == 0) ? 0x00400000 : (ue << 23);
        return Float.intBitsToFloat(bits);
    }

    /** Signed FP8 E4M3FN decode bit-identical to CUDA {@code cvt.rn.f16x2.e4m3x2} across all 256 byte values. */
    public static float decodeSignedE4m3fn(int b) {
        int u = b & 0xFF;
        int sign = (u & 0x80) != 0 ? 0x80000000 : 0;
        int exp = (u >>> 3) & 0x0F;
        int mant = u & 0x07;
        if (exp == 15 && mant == 7) {
            return Float.NaN;
        }
        if (exp == 0) {
            if (mant == 0) {
                return Float.intBitsToFloat(sign);
            }
            float mag = mant * (1.0f / 512.0f);
            return sign != 0 ? -mag : mag;
        }
        return Float.intBitsToFloat(sign | ((exp + 120) << 23) | (mant << 20));
    }

    /**
     * Decode one GGML {@code IQ4_NL} row matching {@code GgmlBlockDecodeTemplates.h} ({@code format == 16}):
     * each 32-element block stores little-endian FP16 scale {@code d} followed by 16 packed bytes where
     * {@code qs[j] & 0x0F} decodes element {@code j} and {@code (qs[j] >>> 4) & 0x0F} decodes element {@code j + 16}.
     */
    static void decodeIq4NlRow(ByteBuffer buf, float[] out, int headDim) {
        int numBlocks = headDim / IQ4_NL_BLOCK_ELEMENTS;
        for (int b = 0; b < numBlocks; b++) {
            float d = halfBitsToFloat(buf.getShort() & 0xFFFF);
            int base = b * IQ4_NL_BLOCK_ELEMENTS;
            for (int j = 0; j < 16; j++) {
                int qByte = buf.get() & 0xFF;
                out[base + j] = d * KVALUES_IQ4_NL[qByte & 0x0F];
                out[base + 16 + j] = d * KVALUES_IQ4_NL[(qByte >>> 4) & 0x0F];
            }
        }
    }

    public synchronized int getCachedRowCount() {
        return rowCache.size();
    }

    private static float halfBitsToFloat(int h) {
        int sign = (h & 0x8000) << 16;
        int exp = (h >>> 10) & 0x1F;
        int mant = h & 0x03FF;
        if (exp == 0) {
            if (mant == 0) return Float.intBitsToFloat(sign);
            while ((mant & 0x0400) == 0) {
                mant <<= 1;
                exp--;
            }
            exp++;
            mant &= ~0x0400;
            return Float.intBitsToFloat(sign | ((exp + 112) << 23) | (mant << 13));
        }
        if (exp == 31) return Float.intBitsToFloat(sign | 0x7F800000 | (mant << 13));
        return Float.intBitsToFloat(sign | ((exp + 112) << 23) | (mant << 13));
    }

    @Override
    public void close() throws IOException {
        channel.close();
        synchronized (this) {
            rowCache.clear();
        }
    }
}
