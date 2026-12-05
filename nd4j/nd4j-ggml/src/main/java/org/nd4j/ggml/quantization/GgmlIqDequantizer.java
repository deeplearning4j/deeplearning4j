/* SPDX-License-Identifier: Apache-2.0 */
package org.nd4j.ggml.quantization;

import org.nd4j.ggml.format.GGMLDataType;
import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.nio.charset.StandardCharsets;
import java.util.HashMap;
import java.util.Map;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

/** Pure-Java GGML importance-quantization reference, with classpath-owned codebooks. */
abstract class GgmlIqDequantizer implements Dequantizer {
    private static final Map<String, long[]> TABLES = loadTables();
    private final GGMLDataType type;

    GgmlIqDequantizer(GGMLDataType type) { this.type = type; }
    @Override public GGMLDataType getQuantType() { return type; }
    @Override public int getBlockSize() { return type.getBlockSize(); }
    @Override public int getBytesPerBlock() { return Math.toIntExact(type.calculateStorageBytes(getBlockSize())); }

    private static Map<String, long[]> loadTables() {
        Map<String, long[]> tables = new HashMap<>();
        try (InputStream input = GgmlIqDequantizer.class.getResourceAsStream("ggml-codebooks.txt")) {
            if (input == null) throw new IOException("Missing GGML reference codebook resource");
            ByteArrayOutputStream bytes = new ByteArrayOutputStream();
            byte[] chunk = new byte[4096];
            for (int n; (n = input.read(chunk)) >= 0;) bytes.write(chunk, 0, n);
            String source = new String(bytes.toByteArray(), StandardCharsets.UTF_8);
            Matcher matcher = Pattern.compile("^GGML_TABLE_BEGIN\\(\\w+,\\s*(\\w+),[^\\n]*\\)\\s*\\n(.*?)GGML_TABLE_END\\(\\)",
                    Pattern.MULTILINE | Pattern.DOTALL).matcher(source);
            while (matcher.find()) {
                String[] tokens = matcher.group(2).trim().split("\\s*,\\s*");
                long[] values = new long[tokens.length];
                for (int i = 0; i < tokens.length; ++i) {
                    String token = tokens[i].trim();
                    values[i] = token.startsWith("0x") ? Long.parseUnsignedLong(token.substring(2), 16)
                            : Long.parseLong(token);
                }
                tables.put(matcher.group(1), values);
            }
            String[] names = {"iq2xxs_grid", "iq2xs_grid", "iq2s_grid", "iq3xxs_grid", "iq3s_grid", "iq1s_grid", "kvalues_iq4nl"};
            int[] sizes = {256, 512, 1024, 256, 512, 2048, 16};
            for (int i = 0; i < names.length; ++i)
                if (!tables.containsKey(names[i]) || tables.get(names[i]).length != sizes[i])
                    throw new IOException("Invalid GGML codebook " + names[i]);
            return tables;
        } catch (IOException | NumberFormatException exception) {
            throw new ExceptionInInitializerError(exception);
        }
    }

    private static int grid(String name, int index, int component, boolean signed) {
        long value = TABLES.get(name)[index];
        if (name.equals("kvalues_iq4nl")) return (int) value;
        int result = (int) ((value >>> (8 * component)) & 255);
        return signed && result >= 128 ? result - 256 : result;
    }
    private static int u8(byte[] bytes, int at) { return bytes[at] & 255; }
    private static int u16(byte[] bytes, int at) { return u8(bytes, at) | (u8(bytes, at + 1) << 8); }
    private static long u32(byte[] bytes, int at) { return u16(bytes, at) | ((long) u16(bytes, at + 2) << 16); }
    private static float half(int bits) {
        int sign = (bits & 0x8000) << 16, exponent = (bits >>> 10) & 31, mantissa = bits & 1023;
        if (exponent == 0) {
            float result = mantissa * 0x1p-24f;
            return sign == 0 ? result : -result;
        }
        return Float.intBitsToFloat(sign | ((exponent == 31 ? 255 : exponent + 112) << 23) | (mantissa << 13));
    }
    private static int paritySigns(int bits) { return bits | ((Integer.bitCount(bits) & 1) << 7); }

    @Override
    public float[] dequantize(byte[] bytes, long numElements) {
        if (numElements < 0 || numElements > Integer.MAX_VALUE)
            throw new IllegalArgumentException("Invalid element count: " + numElements);
        int count = (int) numElements, blockSize = getBlockSize(), packed = getBytesPerBlock();
        int blocks = (int) (numElements / blockSize + (numElements % blockSize == 0 ? 0 : 1));
        if ((long) blocks * packed > bytes.length) throw new IllegalArgumentException("Truncated " + type + " block buffer");
        float[] result = new float[count];
        for (int b = 0; b < blocks; ++b)
            for (int e = 0; e < blockSize && b * blockSize + e < count; ++e)
                result[b * blockSize + e] = decode(bytes, b * packed, type.toGgmlQuantType(), e);
        return result;
    }

    // Field offsets and arithmetic follow ggml-quants.c dequantize_row_iq*.
    private static float decode(byte[] b, int base, int format, int e) {
        int j = e % 32, group = e / 32, l = j / 8, component = j % 8;
        float d = half(u16(b, base));
        if (format == 16 || format == 19) {
            int q = (u8(b, base + (format == 16 ? 2 : 8) + group * 16 + j % 16) >>> (4 * (j / 16))) & 15;
            if (format == 19) {
                int scale = ((u8(b, base + 4 + group / 2) >>> (4 * (group % 2))) & 15)
                        | (((u16(b, base + 2) >>> (2 * group)) & 3) << 4);
                d *= scale - 32;
            }
            return d * grid("kvalues_iq4nl", q, 0, true);
        }
        if (format == 12 || format == 13 || format == 18) {
            int index, signs, scale;
            String table;
            if (format == 12) {
                long aux = u32(b, base + 6 + group * 8);
                index = u8(b, base + 2 + group * 8 + l);
                signs = paritySigns((int) ((aux >>> (7 * l)) & 127));
                scale = (int) (aux >>> 28);
                table = "iq2xxs_grid";
            } else if (format == 13) {
                int bits = u16(b, base + 2 + group * 8 + 2 * l);
                index = bits & 511;
                signs = paritySigns(bits >>> 9);
                scale = (u8(b, base + 66 + group) >>> (4 * (l / 2))) & 15;
                table = "iq2xs_grid";
            } else {
                index = u8(b, base + 2 + group * 4 + l) | (((u8(b, base + 66 + group) >>> (2 * l)) & 3) << 8);
                signs = u8(b, base + 34 + group * 4 + l);
                scale = (u8(b, base + 74 + group) >>> (4 * (l / 2))) & 15;
                table = "iq2s_grid";
            }
            float db = (d * (0.5f + scale)) * 0.25f;
            return (db * grid(table, index, component, false)) * ((signs & (1 << component)) != 0 ? -1f : 1f);
        }
        if (format == 14 || format == 17) {
            int index = u8(b, base + 2 + group * 8 + j / 4), signs, scale;
            float db;
            if (format == 14) {
                long aux = u32(b, base + 66 + group * 4);
                signs = paritySigns((int) ((aux >>> (7 * l)) & 127));
                scale = (int) (aux >>> 28);
                db = (d * (0.5f + scale)) * 0.5f;
            } else {
                index |= ((u8(b, base + 66 + group) >>> (j / 4)) & 1) << 8;
                signs = u8(b, base + 74 + group * 4 + l);
                scale = (u8(b, base + 106 + group / 2) >>> (4 * (group % 2))) & 15;
                db = d * (1 + 2 * scale);
            }
            return (db * grid(format == 14 ? "iq3xxs_grid" : "iq3s_grid", index, component % 4, false))
                    * ((signs & (1 << component)) != 0 ? -1f : 1f);
        }
        int index, scale, delta;
        if (format == 15) {
            int high = u16(b, base + 34 + 2 * group);
            index = u8(b, base + 2 + group * 4 + l) | (((high >>> (3 * l)) & 7) << 8);
            scale = (high >>> 12) & 7;
            delta = high >>> 15;
        } else {
            int high = u8(b, base + 32 + group * 2 + l / 2);
            index = u8(b, base + group * 4 + l) | (((high >>> (4 * (l % 2))) & 7) << 8);
            delta = (high >>> (4 * (l % 2) + 3)) & 1;
            scale = (u16(b, base + 48 + 2 * (group / 2)) >>> (6 * (group % 2) + 3 * (l / 2))) & 7;
            int bits = (u16(b, base + 48) >>> 12) | ((u16(b, base + 50) >>> 8) & 0xf0)
                    | ((u16(b, base + 52) >>> 4) & 0xf00) | (u16(b, base + 54) & 0xf000);
            d = half(bits);
        }
        return (d * (2 * scale + 1)) * (grid("iq1s_grid", index, component, true) + (delta != 0 ? -0.125f : 0.125f));
    }

    @Override
    public QuantizationInfo extractQuantizationInfo(byte[] bytes, long[] shape) {
        long count = 1;
        for (long dim : shape) {
            if (dim < 0) throw new IllegalArgumentException("Negative extent");
            count = Math.multiplyExact(count, dim);
        }
        if (calculateStorageBytes(count) > bytes.length) throw new IllegalArgumentException("Truncated " + type + " block buffer");
        long blocks = count / getBlockSize() + (count % getBlockSize() == 0 ? 0 : 1);
        return QuantizationInfo.builder().quantType(type).blockSize(getBlockSize())
                .numBlocks(Math.toIntExact(blocks)).originalShape(shape).build();
    }
}
