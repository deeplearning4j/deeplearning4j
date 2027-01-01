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

package org.nd4j.linalg.dataset.curation.io;

import org.apache.commons.compress.compressors.snappy.SnappyCompressorInputStream;

import java.io.ByteArrayInputStream;
import java.io.ByteArrayOutputStream;
import java.io.File;
import java.io.IOException;
import java.io.InputStream;
import java.io.RandomAccessFile;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.zip.GZIPInputStream;

/**
 * Pure-Java Apache Parquet v1/v2 table reader and writer with zero external Hadoop/Parquet
 * dependencies.
 *
 * <p>Decodes standard Parquet {@code PAR1} files (Thrift CompactProtocol metadata and page
 * headers, {@code UNCOMPRESSED} / {@code SNAPPY} / {@code GZIP} pages, {@code PLAIN} /
 * {@code PLAIN_DICTIONARY} / {@code RLE_DICTIONARY} / {@code RLE} / {@code BIT_PACKED}
 * encodings, definition and repetition levels, primitive types, and nested struct/list columns
 * such as HuggingFace {@code image: {bytes, path}}, {@code audio: {bytes, path}}, and
 * {@code messages: [{role, content}]}).</p>
 */
public final class ParquetTableReader {

    private static final byte[] MAGIC = new byte[]{'P', 'A', 'R', '1'};

    // Parquet Physical Types
    private static final int TYPE_BOOLEAN = 0;
    private static final int TYPE_INT32 = 1;
    private static final int TYPE_INT64 = 2;
    private static final int TYPE_FLOAT = 4;
    private static final int TYPE_DOUBLE = 5;
    private static final int TYPE_BYTE_ARRAY = 6;
    private static final int TYPE_FIXED_LEN_BYTE_ARRAY = 7;

    // Parquet Converted Types
    private static final int CONVERTED_UTF8 = 0;
    private static final int CONVERTED_LIST = 3;
    private static final int CONVERTED_JSON = 19;

    // Repetition Types
    private static final int REP_REQUIRED = 0;
    private static final int REP_OPTIONAL = 1;
    private static final int REP_REPEATED = 2;

    // Compression Codecs
    private static final int CODEC_UNCOMPRESSED = 0;
    private static final int CODEC_SNAPPY = 1;
    private static final int CODEC_GZIP = 2;

    // Page Types
    private static final int PAGE_DATA_V1 = 0;
    private static final int PAGE_DICTIONARY = 2;
    private static final int PAGE_DATA_V2 = 3;

    // Encodings
    private static final int ENC_PLAIN = 0;
    private static final int ENC_PLAIN_DICTIONARY = 2;
    private static final int ENC_RLE = 3;
    private static final int ENC_BIT_PACKED = 4;
    private static final int ENC_RLE_DICTIONARY = 8;

    private ParquetTableReader() {}

    /** Returns true if the file starts and ends with the 4-byte {@code PAR1} Parquet magic. */
    public static boolean isParquetFile(File file) throws IOException {
        if (file == null || !file.isFile() || file.length() < 12) {
            return false;
        }
        try (RandomAccessFile raf = new RandomAccessFile(file, "r")) {
            byte[] head = new byte[4];
            byte[] tail = new byte[4];
            raf.readFully(head);
            raf.seek(file.length() - 4);
            raf.readFully(tail);
            return Arrays.equals(head, MAGIC) && Arrays.equals(tail, MAGIC);
        }
    }

    /** Reads all rows from a Parquet file into ordered column-name maps. */
    public static List<Map<String, Object>> readRows(File file) throws IOException {
        return readRows(file, 0);
    }

    /**
     * Reads up to {@code maxRows} rows (0 = unlimited) from a Parquet file.
     * Primitive UTF8 columns decode as {@link String}, raw binary as {@code byte[]},
     * nested structs as {@code Map<String, Object>}, and repeated lists as {@code List<Object>}.
     */
    public static List<Map<String, Object>> readRows(File file, int maxRows) throws IOException {
        byte[] allBytes = Files.readAllBytes(file.toPath());
        if (allBytes.length < 12) {
            throw new IOException("Invalid Parquet file (too short): " + file);
        }
        for (int i = 0; i < 4; i++) {
            if (allBytes[i] != MAGIC[i] || allBytes[allBytes.length - 4 + i] != MAGIC[i]) {
                throw new IOException("Invalid Parquet magic in file: " + file);
            }
        }
        int footerLen = ByteBuffer.wrap(allBytes, allBytes.length - 8, 4)
                .order(ByteOrder.LITTLE_ENDIAN).getInt();
        int footerStart = allBytes.length - 8 - footerLen;
        if (footerLen <= 0 || footerStart < 4) {
            throw new IOException("Invalid Parquet footer length: " + footerLen);
        }

        FileMetaData meta = parseFileMetaData(allBytes, footerStart, footerLen);
        List<LeafColumn> leaves = buildLeafColumns(meta.schema);
        Map<String, LeafColumn> leafByPath = new LinkedHashMap<>();
        for (LeafColumn leaf : leaves) {
            leafByPath.put(leaf.pathKey(), leaf);
        }

        List<Map<String, Object>> rows = new ArrayList<>();
        for (RowGroupMeta rg : meta.rowGroups) {
            int rgRows = (int) rg.numRows;
            if (rgRows <= 0) {
                continue;
            }
            int takeRows = maxRows > 0 ? Math.min(rgRows, maxRows - rows.size()) : rgRows;
            if (takeRows <= 0) {
                break;
            }
            List<Map<String, Object>> rgRowList = new ArrayList<>(takeRows);
            for (int r = 0; r < takeRows; r++) {
                rgRowList.add(new LinkedHashMap<>());
            }

            for (ColumnChunkMeta cc : rg.columns) {
                String pathKey = String.join(".", cc.pathInSchema);
                LeafColumn leaf = leafByPath.get(pathKey);
                if (leaf == null) {
                    continue;
                }
                List<List<Object>> perRowValues = readColumnChunk(allBytes, cc, leaf, takeRows);
                for (int r = 0; r < takeRows; r++) {
                    List<Object> vals = r < perRowValues.size() ? perRowValues.get(r) : Collections.emptyList();
                    insertLeafValue(rgRowList.get(r), leaf, vals);
                }
            }
            rows.addAll(rgRowList);
            if (maxRows > 0 && rows.size() >= maxRows) {
                break;
            }
        }
        return rows;
    }

    /**
     * Writes a flat table of rows as a valid Apache Parquet v1 file ({@code PAR1},
     * Thrift CompactProtocol metadata, {@code UNCOMPRESSED} {@code PLAIN} data pages).
     * Supported value types: {@link String}, {@code byte[]}, {@link Integer}, {@link Long},
     * {@link Float}, {@link Double}, {@link Boolean}, and {@code null}.
     */
    public static void writeRows(File file, List<String> columns, List<Map<String, Object>> rows) throws IOException {
        if (file.getParentFile() != null) {
            file.getParentFile().mkdirs();
        }
        int numCols = columns.size();
        int[] types = new int[numCols];
        int[] convertedTypes = new int[numCols];
        Arrays.fill(convertedTypes, -1);

        for (int c = 0; c < numCols; c++) {
            String col = columns.get(c);
            Object sample = null;
            for (Map<String, Object> row : rows) {
                Object v = row.get(col);
                if (v != null) {
                    sample = v;
                    break;
                }
            }
            if (sample instanceof Boolean) {
                types[c] = TYPE_BOOLEAN;
            } else if (sample instanceof Integer) {
                types[c] = TYPE_INT32;
            } else if (sample instanceof Long) {
                types[c] = TYPE_INT64;
            } else if (sample instanceof Float) {
                types[c] = TYPE_FLOAT;
            } else if (sample instanceof Double) {
                types[c] = TYPE_DOUBLE;
            } else if (sample instanceof byte[]) {
                types[c] = TYPE_BYTE_ARRAY;
            } else {
                types[c] = TYPE_BYTE_ARRAY;
                convertedTypes[c] = CONVERTED_UTF8;
            }
        }

        ByteArrayOutputStream out = new ByteArrayOutputStream();
        out.write(MAGIC);

        List<ColumnChunkMeta> writtenChunks = new ArrayList<>();
        long totalByteSize = 0;
        for (int c = 0; c < numCols; c++) {
            String col = columns.get(c);
            int type = types[c];
            int numValues = rows.size();

            // Build definition levels (maxDef = 1, optional column) using RLE/bit-packed hybrid
            ByteArrayOutputStream defRle = new ByteArrayOutputStream();
            ByteArrayOutputStream valBuf = new ByteArrayOutputStream();
            int[] defs = new int[numValues];
            List<Boolean> boolVals = new ArrayList<>();
            for (int r = 0; r < numValues; r++) {
                Object v = rows.get(r).get(col);
                if (v == null) {
                    defs[r] = 0;
                } else {
                    defs[r] = 1;
                    writePlainValue(valBuf, boolVals, type, v);
                }
            }
            if (type == TYPE_BOOLEAN) {
                writePackedBooleans(valBuf, boolVals);
            }
            encodeRleBitWidth1(defRle, defs);
            byte[] defBytes = defRle.toByteArray();
            byte[] valBytes = valBuf.toByteArray();

            ByteArrayOutputStream pagePayload = new ByteArrayOutputStream();
            writeLittleEndianInt(pagePayload, defBytes.length);
            pagePayload.write(defBytes);
            pagePayload.write(valBytes);
            byte[] payloadBytes = pagePayload.toByteArray();

            long pageOffset = out.size();
            byte[] pageHeaderBytes = encodeDataPageV1Header(numValues, payloadBytes.length, payloadBytes.length);
            out.write(pageHeaderBytes);
            out.write(payloadBytes);

            ColumnChunkMeta chunk = new ColumnChunkMeta();
            chunk.type = type;
            chunk.pathInSchema = Collections.singletonList(col);
            chunk.codec = CODEC_UNCOMPRESSED;
            chunk.numValues = numValues;
            chunk.totalUncompressedSize = pageHeaderBytes.length + payloadBytes.length;
            chunk.totalCompressedSize = chunk.totalUncompressedSize;
            chunk.dataPageOffset = pageOffset;
            writtenChunks.add(chunk);
            totalByteSize += chunk.totalUncompressedSize;
        }

        byte[] footer = encodeFileMetaData(columns, types, convertedTypes, rows.size(), writtenChunks, totalByteSize);
        out.write(footer);
        writeLittleEndianInt(out, footer.length);
        out.write(MAGIC);
        Files.write(file.toPath(), out.toByteArray());
    }

    // -------------------------------------------------------------------------
    // Column chunk decoding
    // -------------------------------------------------------------------------

    private static List<List<Object>> readColumnChunk(byte[] allBytes, ColumnChunkMeta cc, LeafColumn leaf, int maxRows)
            throws IOException {
        long startOffset = cc.dictionaryPageOffset > 0 && cc.dictionaryPageOffset < cc.dataPageOffset
                ? cc.dictionaryPageOffset : cc.dataPageOffset;
        long endOffset = startOffset + cc.totalCompressedSize;
        if (endOffset > allBytes.length - 8) {
            endOffset = allBytes.length - 8;
        }

        int pos = (int) startOffset;
        List<Object> dictionary = null;
        List<List<Object>> perRow = new ArrayList<>();
        List<Object> currentRowVals = null;
        long valuesRead = 0;

        while (pos < endOffset && valuesRead < cc.numValues && perRow.size() <= maxRows) {
            ThriftReader tr = new ThriftReader(allBytes, pos, (int) endOffset);
            PageHeader header = parsePageHeader(tr);
            pos = tr.position();
            if (header.compressedPageSize < 0 || pos + header.compressedPageSize > allBytes.length) {
                break;
            }
            byte[] rawPage = Arrays.copyOfRange(allBytes, pos, pos + header.compressedPageSize);
            pos += header.compressedPageSize;

            if (header.type == PAGE_DICTIONARY) {
                byte[] uncompressed = decompress(rawPage, cc.codec, header.uncompressedPageSize);
                dictionary = decodePlainValues(uncompressed, 0, uncompressed.length,
                        header.dictNumValues, cc.type, leaf.isString, leaf.typeLength);
            } else if (header.type == PAGE_DATA_V1) {
                byte[] uncompressed = decompress(rawPage, cc.codec, header.uncompressedPageSize);
                int pagePos = 0;
                int n = header.dataNumValues;
                int[] reps = new int[n];
                int[] defs = new int[n];

                if (leaf.maxRepLevel > 0) {
                    int repByteLen = ByteBuffer.wrap(uncompressed, pagePos, 4)
                            .order(ByteOrder.LITTLE_ENDIAN).getInt();
                    pagePos += 4;
                    decodeHybridRle(uncompressed, pagePos, repByteLen, bitWidth(leaf.maxRepLevel), reps);
                    pagePos += repByteLen;
                }
                if (leaf.maxDefLevel > 0) {
                    int defByteLen = ByteBuffer.wrap(uncompressed, pagePos, 4)
                            .order(ByteOrder.LITTLE_ENDIAN).getInt();
                    pagePos += 4;
                    decodeHybridRle(uncompressed, pagePos, defByteLen, bitWidth(leaf.maxDefLevel), defs);
                    pagePos += defByteLen;
                } else {
                    Arrays.fill(defs, 0);
                }

                int nonNullCount = 0;
                for (int d : defs) {
                    if (d == leaf.maxDefLevel) {
                        nonNullCount++;
                    }
                }
                List<Object> decoded = decodePageValues(uncompressed, pagePos, uncompressed.length - pagePos,
                        nonNullCount, header.dataEncoding, cc.type, leaf.isString, leaf.typeLength, dictionary);
                int valIdx = 0;
                for (int i = 0; i < n; i++) {
                    if (reps[i] == 0) {
                        if (perRow.size() >= maxRows) {
                            break;
                        }
                        currentRowVals = new ArrayList<>();
                        perRow.add(currentRowVals);
                    }
                    if (currentRowVals == null) {
                        currentRowVals = new ArrayList<>();
                        perRow.add(currentRowVals);
                    }
                    if (defs[i] == leaf.maxDefLevel) {
                        currentRowVals.add(valIdx < decoded.size() ? decoded.get(valIdx++) : null);
                    } else if (leaf.maxRepLevel == 0) {
                        currentRowVals.add(null);
                    }
                }
                valuesRead += n;
            } else if (header.type == PAGE_DATA_V2) {
                int n = header.dataNumValues;
                int repLen = header.v2RepLevelsByteLength;
                int defLen = header.v2DefLevelsByteLength;
                int[] reps = new int[n];
                int[] defs = new int[n];
                int off = 0;
                if (leaf.maxRepLevel > 0 && repLen > 0) {
                    decodeHybridRle(rawPage, off, repLen, bitWidth(leaf.maxRepLevel), reps);
                }
                off += repLen;
                if (leaf.maxDefLevel > 0 && defLen > 0) {
                    decodeHybridRle(rawPage, off, defLen, bitWidth(leaf.maxDefLevel), defs);
                }
                off += defLen;
                byte[] valueSlice = Arrays.copyOfRange(rawPage, off, rawPage.length);
                byte[] valueBytes = header.v2IsCompressed
                        ? decompress(valueSlice, cc.codec, header.uncompressedPageSize - repLen - defLen)
                        : valueSlice;

                int nonNullCount = 0;
                for (int d : defs) {
                    if (d == leaf.maxDefLevel) {
                        nonNullCount++;
                    }
                }
                List<Object> decoded = decodePageValues(valueBytes, 0, valueBytes.length,
                        nonNullCount, header.dataEncoding, cc.type, leaf.isString, leaf.typeLength, dictionary);
                int valIdx = 0;
                for (int i = 0; i < n; i++) {
                    if (reps[i] == 0) {
                        if (perRow.size() >= maxRows) {
                            break;
                        }
                        currentRowVals = new ArrayList<>();
                        perRow.add(currentRowVals);
                    }
                    if (currentRowVals == null) {
                        currentRowVals = new ArrayList<>();
                        perRow.add(currentRowVals);
                    }
                    if (defs[i] == leaf.maxDefLevel) {
                        currentRowVals.add(valIdx < decoded.size() ? decoded.get(valIdx++) : null);
                    } else if (leaf.maxRepLevel == 0) {
                        currentRowVals.add(null);
                    }
                }
                valuesRead += n;
            }
        }
        return perRow;
    }

    @SuppressWarnings("unchecked")
    private static void insertLeafValue(Map<String, Object> row, LeafColumn leaf, List<Object> values) {
        List<String> path = leaf.path;
        if (path.size() == 1 && !leaf.isRepeated) {
            row.put(path.get(0), values.isEmpty() ? null : values.get(0));
            return;
        }
        if (!leaf.isRepeated) {
            Map<String, Object> cur = row;
            for (int i = 0; i < path.size() - 1; i++) {
                cur = (Map<String, Object>) cur.computeIfAbsent(path.get(i), k -> new LinkedHashMap<>());
            }
            cur.put(path.get(path.size() - 1), values.isEmpty() ? null : values.get(0));
            return;
        }
        // Repeated leaf: e.g. messages.list.element.role -> List<Map<String, Object>>
        String topCol = path.get(0);
        if (leaf.listFieldName != null) {
            List<Map<String, Object>> list = (List<Map<String, Object>>) row.computeIfAbsent(
                    topCol, k -> new ArrayList<Map<String, Object>>());
            while (list.size() < values.size()) {
                list.add(new LinkedHashMap<>());
            }
            for (int i = 0; i < values.size(); i++) {
                list.get(i).put(leaf.listFieldName, values.get(i));
            }
        } else {
            row.put(topCol, new ArrayList<>(values));
        }
    }

    private static List<Object> decodePageValues(byte[] buf, int offset, int length, int count, int encoding,
                                                 int type, boolean isString, int typeLength, List<Object> dictionary)
            throws IOException {
        if (count == 0) {
            return Collections.emptyList();
        }
        if (encoding == ENC_PLAIN) {
            return decodePlainValues(buf, offset, length, count, type, isString, typeLength);
        }
        if (encoding == ENC_PLAIN_DICTIONARY || encoding == ENC_RLE_DICTIONARY) {
            if (dictionary == null) {
                throw new IOException("Dictionary-encoded Parquet page encountered without preceding dictionary page");
            }
            int bitWidth = buf[offset] & 0xFF;
            int[] indices = new int[count];
            decodeHybridRle(buf, offset + 1, length - 1, bitWidth, indices);
            List<Object> out = new ArrayList<>(count);
            for (int idx : indices) {
                out.add(idx >= 0 && idx < dictionary.size() ? dictionary.get(idx) : null);
            }
            return out;
        }
        if (encoding == ENC_RLE && type == TYPE_BOOLEAN) {
            int rleLen = ByteBuffer.wrap(buf, offset, 4).order(ByteOrder.LITTLE_ENDIAN).getInt();
            int[] bits = new int[count];
            decodeHybridRle(buf, offset + 4, rleLen, 1, bits);
            List<Object> out = new ArrayList<>(count);
            for (int b : bits) {
                out.add(b != 0);
            }
            return out;
        }
        throw new IOException("Unsupported Parquet value encoding: " + encoding);
    }

    private static List<Object> decodePlainValues(byte[] buf, int offset, int length, int count,
                                                  int type, boolean isString, int typeLength) throws IOException {
        List<Object> values = new ArrayList<>(count);
        ByteBuffer bb = ByteBuffer.wrap(buf, offset, length).order(ByteOrder.LITTLE_ENDIAN);
        if (type == TYPE_BOOLEAN) {
            for (int i = 0; i < count; i++) {
                int byteIdx = offset + (i >>> 3);
                int bitIdx = i & 7;
                values.add(((buf[byteIdx] >>> bitIdx) & 1) != 0);
            }
            return values;
        }
        for (int i = 0; i < count; i++) {
            switch (type) {
                case TYPE_INT32:
                    values.add(bb.getInt());
                    break;
                case TYPE_INT64:
                    values.add(bb.getLong());
                    break;
                case TYPE_FLOAT:
                    values.add(bb.getFloat());
                    break;
                case TYPE_DOUBLE:
                    values.add(bb.getDouble());
                    break;
                case TYPE_BYTE_ARRAY: {
                    int len = bb.getInt();
                    byte[] raw = new byte[len];
                    bb.get(raw);
                    values.add(isString ? new String(raw, StandardCharsets.UTF_8) : raw);
                    break;
                }
                case TYPE_FIXED_LEN_BYTE_ARRAY: {
                    byte[] raw = new byte[typeLength];
                    bb.get(raw);
                    values.add(isString ? new String(raw, StandardCharsets.UTF_8) : raw);
                    break;
                }
                default:
                    throw new IOException("Unsupported Parquet physical type: " + type);
            }
        }
        return values;
    }

    private static byte[] decompress(byte[] compressed, int codec, int uncompressedSize) throws IOException {
        if (codec == CODEC_UNCOMPRESSED) {
            return compressed;
        }
        if (codec == CODEC_GZIP) {
            try (InputStream in = new GZIPInputStream(new ByteArrayInputStream(compressed))) {
                return readAllBytes(in, uncompressedSize);
            }
        }
        if (codec == CODEC_SNAPPY) {
            try (InputStream in = new SnappyCompressorInputStream(new ByteArrayInputStream(compressed))) {
                return readAllBytes(in, uncompressedSize);
            }
        }
        throw new IOException("Unsupported Parquet compression codec: " + codec);
    }

    private static byte[] readAllBytes(InputStream in, int expectedSize) throws IOException {
        ByteArrayOutputStream baos = new ByteArrayOutputStream(Math.max(256, expectedSize));
        byte[] tmp = new byte[8192];
        int n;
        while ((n = in.read(tmp)) != -1) {
            baos.write(tmp, 0, n);
        }
        return baos.toByteArray();
    }

    // -------------------------------------------------------------------------
    // Hybrid RLE / Bit-Packed decoder
    // -------------------------------------------------------------------------

    private static void decodeHybridRle(byte[] buf, int offset, int length, int bitWidth, int[] out) {
        if (bitWidth == 0) {
            Arrays.fill(out, 0);
            return;
        }
        int pos = offset;
        int end = offset + length;
        int outPos = 0;
        int mask = (1 << bitWidth) - 1;
        int byteWidth = (bitWidth + 7) / 8;

        while (outPos < out.length && pos < end) {
            long header = 0;
            int shift = 0;
            while (pos < end) {
                int b = buf[pos++] & 0xFF;
                header |= (long) (b & 0x7F) << shift;
                if ((b & 0x80) == 0) {
                    break;
                }
                shift += 7;
            }
            if ((header & 1L) == 0L) {
                // RLE run
                int runLen = (int) (header >>> 1);
                int val = 0;
                for (int i = 0; i < byteWidth && pos < end; i++) {
                    val |= (buf[pos++] & 0xFF) << (i * 8);
                }
                int limit = Math.min(out.length, outPos + runLen);
                Arrays.fill(out, outPos, limit, val);
                outPos = limit;
            } else {
                // Bit-packed run: (header >>> 1) groups of 8 values
                int numGroups = (int) (header >>> 1);
                int totalVals = numGroups * 8;
                int bitPos = 0;
                int totalBytes = (totalVals * bitWidth + 7) / 8;
                for (int i = 0; i < totalVals && outPos < out.length; i++) {
                    int val = 0;
                    for (int b = 0; b < bitWidth; b++) {
                        int globalBit = bitPos + b;
                        int byteIdx = pos + (globalBit >>> 3);
                        int bitInByte = globalBit & 7;
                        if (byteIdx < end && (((buf[byteIdx] >>> bitInByte) & 1) != 0)) {
                            val |= (1 << b);
                        }
                    }
                    out[outPos++] = val & mask;
                    bitPos += bitWidth;
                }
                pos += totalBytes;
            }
        }
    }

    private static int bitWidth(int maxVal) {
        return maxVal <= 0 ? 0 : 32 - Integer.numberOfLeadingZeros(maxVal);
    }

    // -------------------------------------------------------------------------
    // Schema flattening
    // -------------------------------------------------------------------------

    private static List<LeafColumn> buildLeafColumns(List<SchemaElement> schema) {
        List<LeafColumn> leaves = new ArrayList<>();
        if (schema.isEmpty()) {
            return leaves;
        }
        int[] idx = new int[]{0};
        SchemaElement root = schema.get(idx[0]++);
        int children = Math.max(0, root.numChildren);
        for (int i = 0; i < children && idx[0] < schema.size(); i++) {
            collectLeaves(schema, idx, new ArrayList<>(), 0, 0, false, false, leaves);
        }
        return leaves;
    }

    private static void collectLeaves(List<SchemaElement> schema, int[] idx, List<String> prefix,
                                      int maxDef, int maxRep, boolean inRepeated, boolean inList,
                                      List<LeafColumn> out) {
        if (idx[0] >= schema.size()) {
            return;
        }
        SchemaElement elem = schema.get(idx[0]++);
        int def = maxDef + (elem.repetitionType == REP_OPTIONAL || elem.repetitionType == REP_REPEATED ? 1 : 0);
        int rep = maxRep + (elem.repetitionType == REP_REPEATED ? 1 : 0);
        boolean repeated = inRepeated || elem.repetitionType == REP_REPEATED;
        boolean listNode = inList || elem.convertedType == CONVERTED_LIST;

        List<String> nextPath = new ArrayList<>(prefix);
        nextPath.add(elem.name);

        if (elem.numChildren > 0) {
            for (int c = 0; c < elem.numChildren && idx[0] < schema.size(); c++) {
                collectLeaves(schema, idx, nextPath, def, rep, repeated, listNode, out);
            }
        } else {
            LeafColumn leaf = new LeafColumn();
            leaf.path = nextPath;
            leaf.maxDefLevel = def;
            leaf.maxRepLevel = rep;
            leaf.isRepeated = repeated;
            leaf.type = elem.type;
            leaf.typeLength = elem.typeLength;
            leaf.isString = elem.convertedType == CONVERTED_UTF8
                    || elem.convertedType == CONVERTED_JSON
                    || elem.isLogicalString;
            if (repeated && nextPath.size() >= 3) {
                // e.g. messages.list.element.role or conversations.list.element.from
                String last = nextPath.get(nextPath.size() - 1);
                if (!"element".equals(last) && !"item".equals(last) && !"list".equals(last)) {
                    leaf.listFieldName = last;
                }
            }
            out.add(leaf);
        }
    }

    // -------------------------------------------------------------------------
    // Parquet writer helpers (PLAIN + RLE def levels)
    // -------------------------------------------------------------------------

    private static void writePlainValue(ByteArrayOutputStream out, List<Boolean> boolVals, int type, Object val)
            throws IOException {
        switch (type) {
            case TYPE_BOOLEAN:
                boolVals.add((Boolean) val);
                break;
            case TYPE_INT32:
                writeLittleEndianInt(out, ((Number) val).intValue());
                break;
            case TYPE_INT64:
                writeLittleEndianLong(out, ((Number) val).longValue());
                break;
            case TYPE_FLOAT:
                writeLittleEndianInt(out, Float.floatToRawIntBits(((Number) val).floatValue()));
                break;
            case TYPE_DOUBLE:
                writeLittleEndianLong(out, Double.doubleToRawLongBits(((Number) val).doubleValue()));
                break;
            case TYPE_BYTE_ARRAY: {
                byte[] bytes = val instanceof byte[]
                        ? (byte[]) val
                        : String.valueOf(val).getBytes(StandardCharsets.UTF_8);
                writeLittleEndianInt(out, bytes.length);
                out.write(bytes);
                break;
            }
            default:
                throw new IOException("Unsupported writer type: " + type);
        }
    }

    private static void writePackedBooleans(ByteArrayOutputStream out, List<Boolean> bools) {
        int numBytes = (bools.size() + 7) / 8;
        byte[] packed = new byte[numBytes];
        for (int i = 0; i < bools.size(); i++) {
            if (Boolean.TRUE.equals(bools.get(i))) {
                packed[i >>> 3] |= (byte) (1 << (i & 7));
            }
        }
        out.write(packed, 0, packed.length);
    }

    private static void encodeRleBitWidth1(ByteArrayOutputStream out, int[] levels) {
        int i = 0;
        while (i < levels.length) {
            int val = levels[i];
            int run = 1;
            while (i + run < levels.length && levels[i + run] == val) {
                run++;
            }
            writeUnsignedVarint(out, ((long) run) << 1);
            out.write(val & 0xFF);
            i += run;
        }
    }

    private static byte[] encodeDataPageV1Header(int numValues, int uncompressedSize, int compressedSize) {
        ThriftWriter tw = new ThriftWriter();
        // PageHeader: field 1 type (i32), 2 uncompressed_page_size (i32), 3 compressed_page_size (i32),
        //             5 data_page_header (struct)
        tw.writeI32Field(1, PAGE_DATA_V1);
        tw.writeI32Field(2, uncompressedSize);
        tw.writeI32Field(3, compressedSize);
        tw.beginStructField(5);
        tw.writeI32Field(1, numValues);
        tw.writeI32Field(2, ENC_PLAIN);
        tw.writeI32Field(3, ENC_RLE);
        tw.writeI32Field(4, ENC_RLE);
        tw.endStruct();
        tw.endStruct();
        return tw.toByteArray();
    }

    private static byte[] encodeFileMetaData(List<String> columns, int[] types, int[] convertedTypes,
                                             long numRows, List<ColumnChunkMeta> chunks, long totalByteSize) {
        ThriftWriter tw = new ThriftWriter();
        // FileMetaData: 1 version (i32), 2 schema (list<SchemaElement>), 3 num_rows (i64), 4 row_groups (list<RowGroup>)
        tw.writeI32Field(1, 1);
        tw.beginListField(2, 12, columns.size() + 1); // 12 = STRUCT
        // Root schema element
        tw.beginListStruct();
        tw.writeStringField(4, "schema");
        tw.writeI32Field(5, columns.size());
        tw.endStruct();
        // Leaf column schema elements
        for (int i = 0; i < columns.size(); i++) {
            tw.beginListStruct();
            tw.writeI32Field(1, types[i]);
            tw.writeI32Field(3, REP_OPTIONAL);
            tw.writeStringField(4, columns.get(i));
            if (convertedTypes[i] >= 0) {
                tw.writeI32Field(6, convertedTypes[i]);
            }
            tw.endStruct();
        }
        tw.writeI64Field(3, numRows);
        tw.beginListField(4, 12, 1);
        // Single RowGroup
        tw.beginListStruct();
        tw.beginListField(1, 12, chunks.size());
        for (ColumnChunkMeta cc : chunks) {
            tw.beginListStruct();
            tw.writeI64Field(2, cc.dataPageOffset);
            tw.beginStructField(3); // ColumnMetaData
            tw.writeI32Field(1, cc.type);
            tw.beginListField(2, 5, 2); // list<i32> encodings
            tw.writeZigZagI32(ENC_PLAIN);
            tw.writeZigZagI32(ENC_RLE);
            tw.beginListField(3, 8, cc.pathInSchema.size()); // list<string> path_in_schema
            for (String seg : cc.pathInSchema) {
                tw.writeStringBody(seg);
            }
            tw.writeI32Field(4, cc.codec);
            tw.writeI64Field(5, cc.numValues);
            tw.writeI64Field(6, cc.totalUncompressedSize);
            tw.writeI64Field(7, cc.totalCompressedSize);
            tw.writeI64Field(9, cc.dataPageOffset);
            tw.endStruct(); // ColumnMetaData
            tw.endStruct(); // ColumnChunk
        }
        tw.writeI64Field(2, totalByteSize);
        tw.writeI64Field(3, numRows);
        tw.endStruct(); // RowGroup
        tw.endStruct(); // FileMetaData
        return tw.toByteArray();
    }

    private static void writeLittleEndianInt(ByteArrayOutputStream out, int v) {
        out.write(v & 0xFF);
        out.write((v >>> 8) & 0xFF);
        out.write((v >>> 16) & 0xFF);
        out.write((v >>> 24) & 0xFF);
    }

    private static void writeLittleEndianLong(ByteArrayOutputStream out, long v) {
        for (int i = 0; i < 8; i++) {
            out.write((int) ((v >>> (i * 8)) & 0xFF));
        }
    }

    private static void writeUnsignedVarint(ByteArrayOutputStream out, long value) {
        long v = value;
        while ((v & ~0x7FL) != 0L) {
            out.write((int) ((v & 0x7FL) | 0x80L));
            v >>>= 7;
        }
        out.write((int) (v & 0x7FL));
    }

    // -------------------------------------------------------------------------
    // Minimal Thrift CompactProtocol structs & parser
    // -------------------------------------------------------------------------

    private static final class FileMetaData {
        final List<SchemaElement> schema = new ArrayList<>();
        final List<RowGroupMeta> rowGroups = new ArrayList<>();
    }

    private static final class SchemaElement {
        int type = -1;
        int typeLength = 0;
        int repetitionType = REP_REQUIRED;
        String name = "";
        int numChildren = 0;
        int convertedType = -1;
        boolean isLogicalString = false;
    }

    private static final class RowGroupMeta {
        final List<ColumnChunkMeta> columns = new ArrayList<>();
        long numRows = 0;
    }

    private static final class ColumnChunkMeta {
        int type = -1;
        List<String> pathInSchema = Collections.emptyList();
        int codec = CODEC_UNCOMPRESSED;
        long numValues = 0;
        long totalUncompressedSize = 0;
        long totalCompressedSize = 0;
        long dataPageOffset = 0;
        long dictionaryPageOffset = 0;
    }

    private static final class PageHeader {
        int type = -1;
        int uncompressedPageSize = 0;
        int compressedPageSize = 0;
        int dataNumValues = 0;
        int dataEncoding = ENC_PLAIN;
        int dictNumValues = 0;
        int v2DefLevelsByteLength = 0;
        int v2RepLevelsByteLength = 0;
        boolean v2IsCompressed = true;
    }

    private static final class LeafColumn {
        List<String> path = Collections.emptyList();
        int maxDefLevel;
        int maxRepLevel;
        boolean isRepeated;
        int type;
        int typeLength;
        boolean isString;
        String listFieldName;

        String pathKey() {
            return String.join(".", path);
        }
    }

    private static FileMetaData parseFileMetaData(byte[] data, int offset, int length) throws IOException {
        ThriftReader tr = new ThriftReader(data, offset, offset + length);
        FileMetaData meta = new FileMetaData();
        tr.pushStruct();
        while (true) {
            int[] f = tr.readFieldHeader();
            if (f == null) {
                break;
            }
            int fieldId = f[0];
            int wireType = f[1];
            if (fieldId == 2 && wireType == ThriftReader.LIST) {
                int[] list = tr.readListHeader();
                for (int i = 0; i < list[1]; i++) {
                    meta.schema.add(parseSchemaElement(tr));
                }
            } else if (fieldId == 4 && wireType == ThriftReader.LIST) {
                int[] list = tr.readListHeader();
                for (int i = 0; i < list[1]; i++) {
                    meta.rowGroups.add(parseRowGroup(tr));
                }
            } else {
                tr.skip(wireType);
            }
        }
        tr.popStruct();
        return meta;
    }

    private static SchemaElement parseSchemaElement(ThriftReader tr) throws IOException {
        SchemaElement elem = new SchemaElement();
        tr.pushStruct();
        while (true) {
            int[] f = tr.readFieldHeader();
            if (f == null) {
                break;
            }
            int id = f[0];
            int wt = f[1];
            switch (id) {
                case 1: elem.type = tr.readI32(); break;
                case 2: elem.typeLength = tr.readI32(); break;
                case 3: elem.repetitionType = tr.readI32(); break;
                case 4: elem.name = tr.readString(); break;
                case 5: elem.numChildren = tr.readI32(); break;
                case 6: elem.convertedType = tr.readI32(); break;
                case 10: // LogicalType union: field 1 = STRING, field 11 = JSON
                    elem.isLogicalString = parseLogicalTypeIsString(tr);
                    break;
                default: tr.skip(wt); break;
            }
        }
        tr.popStruct();
        return elem;
    }

    private static boolean parseLogicalTypeIsString(ThriftReader tr) throws IOException {
        boolean isStr = false;
        tr.pushStruct();
        while (true) {
            int[] f = tr.readFieldHeader();
            if (f == null) {
                break;
            }
            if (f[0] == 1 || f[0] == 11) {
                isStr = true;
            }
            tr.skip(f[1]);
        }
        tr.popStruct();
        return isStr;
    }

    private static RowGroupMeta parseRowGroup(ThriftReader tr) throws IOException {
        RowGroupMeta rg = new RowGroupMeta();
        tr.pushStruct();
        while (true) {
            int[] f = tr.readFieldHeader();
            if (f == null) {
                break;
            }
            if (f[0] == 1 && f[1] == ThriftReader.LIST) {
                int[] list = tr.readListHeader();
                for (int i = 0; i < list[1]; i++) {
                    rg.columns.add(parseColumnChunk(tr));
                }
            } else if (f[0] == 3) {
                rg.numRows = tr.readI64();
            } else {
                tr.skip(f[1]);
            }
        }
        tr.popStruct();
        return rg;
    }

    private static ColumnChunkMeta parseColumnChunk(ThriftReader tr) throws IOException {
        ColumnChunkMeta cc = new ColumnChunkMeta();
        tr.pushStruct();
        while (true) {
            int[] f = tr.readFieldHeader();
            if (f == null) {
                break;
            }
            if (f[0] == 3 && f[1] == ThriftReader.STRUCT) {
                parseColumnMetaData(tr, cc);
            } else {
                tr.skip(f[1]);
            }
        }
        tr.popStruct();
        return cc;
    }

    private static void parseColumnMetaData(ThriftReader tr, ColumnChunkMeta cc) throws IOException {
        tr.pushStruct();
        while (true) {
            int[] f = tr.readFieldHeader();
            if (f == null) {
                break;
            }
            switch (f[0]) {
                case 1: cc.type = tr.readI32(); break;
                case 3: {
                    int[] list = tr.readListHeader();
                    List<String> path = new ArrayList<>(list[1]);
                    for (int i = 0; i < list[1]; i++) {
                        path.add(tr.readString());
                    }
                    cc.pathInSchema = path;
                    break;
                }
                case 4: cc.codec = tr.readI32(); break;
                case 5: cc.numValues = tr.readI64(); break;
                case 6: cc.totalUncompressedSize = tr.readI64(); break;
                case 7: cc.totalCompressedSize = tr.readI64(); break;
                case 9: cc.dataPageOffset = tr.readI64(); break;
                case 11: cc.dictionaryPageOffset = tr.readI64(); break;
                default: tr.skip(f[1]); break;
            }
        }
        tr.popStruct();
    }

    private static PageHeader parsePageHeader(ThriftReader tr) throws IOException {
        PageHeader ph = new PageHeader();
        tr.pushStruct();
        while (true) {
            int[] f = tr.readFieldHeader();
            if (f == null) {
                break;
            }
            switch (f[0]) {
                case 1: ph.type = tr.readI32(); break;
                case 2: ph.uncompressedPageSize = tr.readI32(); break;
                case 3: ph.compressedPageSize = tr.readI32(); break;
                case 5: parseDataPageHeaderV1(tr, ph); break;
                case 7: parseDictionaryPageHeader(tr, ph); break;
                case 8: parseDataPageHeaderV2(tr, ph); break;
                default: tr.skip(f[1]); break;
            }
        }
        tr.popStruct();
        return ph;
    }

    private static void parseDataPageHeaderV1(ThriftReader tr, PageHeader ph) throws IOException {
        tr.pushStruct();
        while (true) {
            int[] f = tr.readFieldHeader();
            if (f == null) {
                break;
            }
            if (f[0] == 1) {
                ph.dataNumValues = tr.readI32();
            } else if (f[0] == 2) {
                ph.dataEncoding = tr.readI32();
            } else {
                tr.skip(f[1]);
            }
        }
        tr.popStruct();
    }

    private static void parseDictionaryPageHeader(ThriftReader tr, PageHeader ph) throws IOException {
        tr.pushStruct();
        while (true) {
            int[] f = tr.readFieldHeader();
            if (f == null) {
                break;
            }
            if (f[0] == 1) {
                ph.dictNumValues = tr.readI32();
            } else {
                tr.skip(f[1]);
            }
        }
        tr.popStruct();
    }

    private static void parseDataPageHeaderV2(ThriftReader tr, PageHeader ph) throws IOException {
        tr.pushStruct();
        while (true) {
            int[] f = tr.readFieldHeader();
            if (f == null) {
                break;
            }
            switch (f[0]) {
                case 1: ph.dataNumValues = tr.readI32(); break;
                case 4: ph.dataEncoding = tr.readI32(); break;
                case 5: ph.v2DefLevelsByteLength = tr.readI32(); break;
                case 6: ph.v2RepLevelsByteLength = tr.readI32(); break;
                case 7: ph.v2IsCompressed = (f[1] == ThriftReader.BOOL_TRUE); break;
                default: tr.skip(f[1]); break;
            }
        }
        tr.popStruct();
    }

    /** Minimal Thrift CompactProtocol reader. */
    private static final class ThriftReader {
        static final int BOOL_TRUE = 1;
        static final int BOOL_FALSE = 2;
        static final int BYTE = 3;
        static final int I16 = 4;
        static final int I32 = 5;
        static final int I64 = 6;
        static final int DOUBLE = 7;
        static final int BINARY = 8;
        static final int LIST = 9;
        static final int SET = 10;
        static final int MAP = 11;
        static final int STRUCT = 12;

        private final byte[] buf;
        private final int limit;
        private int pos;
        private final int[] lastFieldStack = new int[32];
        private int stackDepth = 0;

        ThriftReader(byte[] buf, int offset, int limit) {
            this.buf = buf;
            this.pos = offset;
            this.limit = limit;
        }

        int position() {
            return pos;
        }

        void pushStruct() {
            lastFieldStack[stackDepth++] = 0;
        }

        void popStruct() {
            stackDepth--;
        }

        int[] readFieldHeader() throws IOException {
            if (pos >= limit) {
                return null;
            }
            int b = buf[pos++] & 0xFF;
            if (b == 0) {
                return null;
            }
            int delta = (b >>> 4) & 0x0F;
            int wireType = b & 0x0F;
            int fieldId;
            if (delta == 0) {
                fieldId = (int) readZigZagVarint();
            } else {
                fieldId = lastFieldStack[stackDepth - 1] + delta;
            }
            lastFieldStack[stackDepth - 1] = fieldId;
            return new int[]{fieldId, wireType};
        }

        int readI32() throws IOException {
            return (int) readZigZagVarint();
        }

        long readI64() throws IOException {
            return readZigZagVarint();
        }

        String readString() throws IOException {
            int len = (int) readUnsignedVarint();
            String s = new String(buf, pos, len, StandardCharsets.UTF_8);
            pos += len;
            return s;
        }

        int[] readListHeader() throws IOException {
            int b = buf[pos++] & 0xFF;
            int size = (b >>> 4) & 0x0F;
            int elemType = b & 0x0F;
            if (size == 15) {
                size = (int) readUnsignedVarint();
            }
            return new int[]{elemType, size};
        }

        void skip(int wireType) throws IOException {
            switch (wireType) {
                case BOOL_TRUE:
                case BOOL_FALSE:
                    break;
                case BYTE:
                    pos += 1;
                    break;
                case I16:
                case I32:
                case I64:
                    readUnsignedVarint();
                    break;
                case DOUBLE:
                    pos += 8;
                    break;
                case BINARY: {
                    int len = (int) readUnsignedVarint();
                    pos += len;
                    break;
                }
                case LIST:
                case SET: {
                    int[] lh = readListHeader();
                    for (int i = 0; i < lh[1]; i++) {
                        skip(lh[0]);
                    }
                    break;
                }
                case MAP: {
                    int size = (int) readUnsignedVarint();
                    if (size > 0) {
                        int kv = buf[pos++] & 0xFF;
                        int kType = (kv >>> 4) & 0x0F;
                        int vType = kv & 0x0F;
                        for (int i = 0; i < size; i++) {
                            skip(kType);
                            skip(vType);
                        }
                    }
                    break;
                }
                case STRUCT: {
                    pushStruct();
                    while (true) {
                        int[] f = readFieldHeader();
                        if (f == null) {
                            break;
                        }
                        skip(f[1]);
                    }
                    popStruct();
                    break;
                }
                default:
                    throw new IOException("Unknown Thrift CompactProtocol wire type: " + wireType);
            }
        }

        private long readUnsignedVarint() throws IOException {
            long result = 0;
            int shift = 0;
            while (pos < limit) {
                int b = buf[pos++] & 0xFF;
                result |= (long) (b & 0x7F) << shift;
                if ((b & 0x80) == 0) {
                    return result;
                }
                shift += 7;
            }
            throw new IOException("Unexpected EOF while reading Thrift varint");
        }

        private long readZigZagVarint() throws IOException {
            long n = readUnsignedVarint();
            return (n >>> 1) ^ -(n & 1L);
        }
    }

    /** Minimal Thrift CompactProtocol writer. */
    private static final class ThriftWriter {
        private final ByteArrayOutputStream out = new ByteArrayOutputStream();
        private final int[] lastFieldStack = new int[32];
        private int depth = 1; // top-level struct

        void beginStructField(int fieldId) {
            writeFieldHeader(fieldId, ThriftReader.STRUCT);
            lastFieldStack[depth++] = 0;
        }

        void beginListStruct() {
            lastFieldStack[depth++] = 0;
        }

        void endStruct() {
            out.write(0);
            if (depth > 0) {
                depth--;
            }
        }

        void writeI32Field(int fieldId, int val) {
            writeFieldHeader(fieldId, ThriftReader.I32);
            writeZigZagI32(val);
        }

        void writeI64Field(int fieldId, long val) {
            writeFieldHeader(fieldId, ThriftReader.I64);
            writeZigZagI64(val);
        }

        void writeStringField(int fieldId, String val) {
            writeFieldHeader(fieldId, ThriftReader.BINARY);
            writeStringBody(val);
        }

        void writeStringBody(String val) {
            byte[] bytes = val.getBytes(StandardCharsets.UTF_8);
            writeUnsignedVarint(out, bytes.length);
            out.write(bytes, 0, bytes.length);
        }

        void beginListField(int fieldId, int elemType, int size) {
            writeFieldHeader(fieldId, ThriftReader.LIST);
            if (size < 15) {
                out.write((size << 4) | (elemType & 0x0F));
            } else {
                out.write(0xF0 | (elemType & 0x0F));
                writeUnsignedVarint(out, size);
            }
        }

        void writeZigZagI32(int val) {
            long zz = ((long) val << 1) ^ (val >> 31);
            writeUnsignedVarint(out, zz & 0xFFFFFFFFL);
        }

        void writeZigZagI64(long val) {
            long zz = (val << 1) ^ (val >> 63);
            writeUnsignedVarint(out, zz);
        }

        private void writeFieldHeader(int fieldId, int wireType) {
            int last = lastFieldStack[depth - 1];
            int delta = fieldId - last;
            if (delta > 0 && delta <= 15) {
                out.write((delta << 4) | (wireType & 0x0F));
            } else {
                out.write(wireType & 0x0F);
                writeZigZagI32(fieldId);
            }
            lastFieldStack[depth - 1] = fieldId;
        }

        byte[] toByteArray() {
            return out.toByteArray();
        }
    }
}
