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

package org.nd4j.torchscript.ir;

import lombok.extern.slf4j.Slf4j;
import org.nd4j.torchscript.TorchScriptImportException;

import java.io.ByteArrayInputStream;
import java.io.ByteArrayOutputStream;
import java.io.DataInputStream;
import java.io.EOFException;
import java.io.IOException;
import java.math.BigInteger;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.charset.StandardCharsets;
import java.util.ArrayDeque;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.Deque;
import java.util.HashMap;
import java.util.LinkedHashMap;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;

/**
 * Parser for Python pickle format (protocols 0 through 5) used in PyTorch
 * and TorchScript model files.
 *
 * <p>Uses a null-safe operand stack and {@link Map}-backed memo table so Python
 * {@code None} values, sparse memo indices, {@code collections.OrderedDict},
 * arbitrary-precision integers, and persistent storage IDs are all handled safely.
 */
@Slf4j
public class PickleParser {

    // Maximum single string/bytes payload allowed in a pickle stream (256 MiB)
    private static final int MAX_PAYLOAD_BYTES = 256 * 1024 * 1024;

    // Pickle opcodes (protocols 0-5)
    private static final byte PROTO = (byte) 0x80;
    private static final byte FRAME = (byte) 0x95;
    private static final byte STOP = '.';
    private static final byte MARK = '(';
    private static final byte POP = '0';
    private static final byte POP_MARK = '1';
    private static final byte DUP = '2';
    private static final byte NONE = 'N';
    private static final byte NEWTRUE = (byte) 0x88;
    private static final byte NEWFALSE = (byte) 0x89;
    private static final byte INT = 'I';
    private static final byte BININT = 'J';
    private static final byte BININT1 = 'K';
    private static final byte BININT2 = 'M';
    private static final byte LONG = 'L';
    private static final byte LONG1 = (byte) 0x8a;
    private static final byte LONG4 = (byte) 0x8b;
    private static final byte FLOAT = 'F';
    private static final byte BINFLOAT = 'G';
    private static final byte STRING = 'S';
    private static final byte SHORT_BINSTRING = 'U';
    private static final byte BINSTRING = 'T';
    private static final byte SHORT_BINBYTES = 'C';
    private static final byte BINBYTES = 'B';
    private static final byte BINBYTES8 = (byte) 0x8e;
    private static final byte BYTEARRAY8 = (byte) 0x96;
    private static final byte NEXT_BUFFER = (byte) 0x97;
    private static final byte READONLY_BUFFER = (byte) 0x98;
    private static final byte SHORT_BINUNICODE = (byte) 0x8c;
    private static final byte BINUNICODE = 'X';
    private static final byte BINUNICODE8 = (byte) 0x8d;
    private static final byte UNICODE = 'V';
    private static final byte EMPTY_LIST = ']';
    private static final byte APPEND = 'a';
    private static final byte APPENDS = 'e';
    private static final byte LIST = 'l';
    private static final byte EMPTY_TUPLE = ')';
    private static final byte TUPLE = 't';
    private static final byte TUPLE1 = (byte) 0x85;
    private static final byte TUPLE2 = (byte) 0x86;
    private static final byte TUPLE3 = (byte) 0x87;
    private static final byte EMPTY_DICT = '}';
    private static final byte DICT = 'd';
    private static final byte SETITEM = 's';
    private static final byte SETITEMS = 'u';
    private static final byte GLOBAL = 'c';
    private static final byte STACK_GLOBAL = (byte) 0x93;
    private static final byte REDUCE = 'R';
    private static final byte BUILD = 'b';
    private static final byte INST = 'i';
    private static final byte OBJ = 'o';
    private static final byte NEWOBJ = (byte) 0x81;
    private static final byte NEWOBJ_EX = (byte) 0x92;
    private static final byte GET = 'g';
    private static final byte BINGET = 'h';
    private static final byte LONG_BINGET = 'j';
    private static final byte PUT = 'p';
    private static final byte BINPUT = 'q';
    private static final byte LONG_BINPUT = 'r';
    private static final byte MEMOIZE = (byte) 0x94;
    private static final byte EXT1 = (byte) 0x82;
    private static final byte EXT2 = (byte) 0x83;
    private static final byte EXT4 = (byte) 0x84;
    private static final byte EMPTY_SET = (byte) 0x8f;
    private static final byte ADDITEMS = (byte) 0x90;
    private static final byte FROZENSET = (byte) 0x91;
    private static final byte PERSID = 'P';
    private static final byte BINPERSID = 'Q';

    private PickleParser() {
        // Utility class
    }

    /**
     * Parse a pickle byte array.
     *
     * @param data the pickle data
     * @return the parsed object (may be {@code null} if the pickled value is Python {@code None})
     * @throws TorchScriptImportException if parsing fails
     */
    public static Object parse(byte[] data) throws TorchScriptImportException {
        if (data == null || data.length == 0) {
            throw new TorchScriptImportException("Pickle data is null or empty");
        }
        try {
            PickleStack stack = new PickleStack(data);
            return stack.parse();
        } catch (IOException e) {
            throw new TorchScriptImportException("Failed to parse pickle data: " + e.getMessage(), e);
        }
    }

    /**
     * Parse pickle data and extract any top-level graph metadata.
     *
     * @param data the pickle data
     * @return parsed graph
     * @throws TorchScriptImportException if parsing fails
     */
    public static TorchScriptGraph parseGraph(byte[] data) throws TorchScriptImportException {
        Object result = parse(data);
        TorchScriptGraph.TorchScriptGraphBuilder builder = TorchScriptGraph.builder();

        if (result instanceof ReduceResult) {
            ReduceResult rr = (ReduceResult) result;
            if (rr.callable instanceof GlobalRef) {
                builder.name(((GlobalRef) rr.callable).name);
            }
        } else if (result instanceof Map) {
            Map<?, ?> map = (Map<?, ?>) result;
            if (map.containsKey("model") && map.get("model") instanceof Map) {
                Map<?, ?> model = (Map<?, ?>) map.get("model");
                if (model.containsKey("name")) {
                    builder.name(String.valueOf(model.get("name")));
                }
            }
        }

        return builder.build();
    }

    /**
     * Internal stack-based pickle virtual machine.
     * Uses an {@link ArrayList} as a null-safe stack so Python {@code None} can be pushed,
     * duplicated, memoized, and stored inside containers without throwing NPE.
     */
    private static class PickleStack {
        private final DataInputStream dis;
        private final List<Object> stack = new ArrayList<>();
        private final Map<Integer, Object> memo = new HashMap<>();
        private final Deque<Integer> marks = new ArrayDeque<>();
        private int protocol = 0;

        PickleStack(byte[] data) {
            this.dis = new DataInputStream(new ByteArrayInputStream(data));
        }

        private void push(Object value) {
            stack.add(value);
        }

        private Object pop() throws TorchScriptImportException {
            if (stack.isEmpty()) {
                throw new TorchScriptImportException("Pickle stack underflow");
            }
            return stack.remove(stack.size() - 1);
        }

        private Object peek() throws TorchScriptImportException {
            if (stack.isEmpty()) {
                throw new TorchScriptImportException("Pickle stack underflow on peek");
            }
            return stack.get(stack.size() - 1);
        }

        Object parse() throws IOException, TorchScriptImportException {
            while (true) {
                int opcode = dis.read();
                if (opcode == -1) {
                    throw new TorchScriptImportException("Unexpected end of pickle stream before STOP opcode");
                }

                switch ((byte) opcode) {
                    case PROTO:
                        protocol = dis.readUnsignedByte();
                        log.debug("Pickle protocol: {}", protocol);
                        break;

                    case FRAME:
                        // Read and discard 8-byte frame length while verifying EOF
                        readLongLE();
                        break;

                    case STOP:
                        return stack.isEmpty() ? null : pop();

                    case MARK:
                        marks.push(stack.size());
                        break;

                    case POP:
                        if (!stack.isEmpty()) {
                            pop();
                        }
                        break;

                    case POP_MARK:
                        popMark();
                        break;

                    case DUP:
                        push(peek());
                        break;

                    case NONE:
                        push(null);
                        break;

                    case NEWTRUE:
                        push(Boolean.TRUE);
                        break;

                    case NEWFALSE:
                        push(Boolean.FALSE);
                        break;

                    case INT:
                        push(parseTextInt(readLine()));
                        break;

                    case BININT:
                        push(readIntLE());
                        break;

                    case BININT1:
                        push(dis.readUnsignedByte());
                        break;

                    case BININT2:
                        push(readUnsignedShortLE());
                        break;

                    case LONG:
                        push(parseTextLong(readLine()));
                        break;

                    case LONG1: {
                        int len1 = dis.readUnsignedByte();
                        push(readSignedLittleEndianInteger(len1));
                        break;
                    }

                    case LONG4: {
                        int len4 = readValidatedLength(readIntLE(), "LONG4");
                        push(readSignedLittleEndianInteger(len4));
                        break;
                    }

                    case FLOAT:
                        push(parseTextFloat(readLine()));
                        break;

                    case BINFLOAT:
                        push(readDoubleBE());
                        break;

                    case STRING:
                        push(unescapePythonString(readLine()));
                        break;

                    case SHORT_BINSTRING: {
                        int slen = dis.readUnsignedByte();
                        byte[] sbytes = readBytes(slen);
                        push(new String(sbytes, StandardCharsets.ISO_8859_1));
                        break;
                    }

                    case BINSTRING: {
                        int blen = readValidatedLength(readIntLE(), "BINSTRING");
                        byte[] bbytes = readBytes(blen);
                        push(new String(bbytes, StandardCharsets.ISO_8859_1));
                        break;
                    }

                    case SHORT_BINBYTES: {
                        int slen = dis.readUnsignedByte();
                        push(readBytes(slen));
                        break;
                    }

                    case BINBYTES: {
                        int blen = readValidatedUnsignedIntLength(readIntLE(), "BINBYTES");
                        push(readBytes(blen));
                        break;
                    }

                    case BINBYTES8:
                    case BYTEARRAY8: {
                        long blen8 = readLongLE();
                        int len = readValidatedLongLength(blen8, "BINBYTES8/BYTEARRAY8");
                        push(readBytes(len));
                        break;
                    }

                    case NEXT_BUFFER:
                        push(new OutOfBandBuffer());
                        break;

                    case READONLY_BUFFER:
                        // Marks top-of-stack buffer read-only; no value change required
                        break;

                    case UNICODE:
                        push(unescapeRawUnicode(readLine()));
                        break;

                    case SHORT_BINUNICODE: {
                        int ulen = dis.readUnsignedByte();
                        push(new String(readBytes(ulen), StandardCharsets.UTF_8));
                        break;
                    }

                    case BINUNICODE: {
                        int ulen4 = readValidatedUnsignedIntLength(readIntLE(), "BINUNICODE");
                        push(new String(readBytes(ulen4), StandardCharsets.UTF_8));
                        break;
                    }

                    case BINUNICODE8: {
                        long ulen8 = readLongLE();
                        int len = readValidatedLongLength(ulen8, "BINUNICODE8");
                        push(new String(readBytes(len), StandardCharsets.UTF_8));
                        break;
                    }

                    case EMPTY_LIST:
                        push(new ArrayList<>());
                        break;

                    case EMPTY_TUPLE:
                        push(Collections.emptyList());
                        break;

                    case EMPTY_DICT:
                        push(new LinkedHashMap<>());
                        break;

                    case EMPTY_SET:
                        push(new LinkedHashSet<>());
                        break;

                    case TUPLE:
                        push(new ArrayList<>(popMark()));
                        break;

                    case TUPLE1:
                        push(new ArrayList<>(Collections.singletonList(pop())));
                        break;

                    case TUPLE2: {
                        Object t2b = pop();
                        Object t2a = pop();
                        push(new ArrayList<>(Arrays.asList(t2a, t2b)));
                        break;
                    }

                    case TUPLE3: {
                        Object t3c = pop();
                        Object t3b = pop();
                        Object t3a = pop();
                        push(new ArrayList<>(Arrays.asList(t3a, t3b, t3c)));
                        break;
                    }

                    case LIST:
                        push(new ArrayList<>(popMark()));
                        break;

                    case FROZENSET:
                        push(new LinkedHashSet<>(popMark()));
                        break;

                    case DICT:
                        handleDict();
                        break;

                    case APPEND:
                        handleAppend();
                        break;

                    case APPENDS:
                        handleAppends();
                        break;

                    case SETITEM:
                        handleSetItem();
                        break;

                    case SETITEMS:
                        handleSetItems();
                        break;

                    case ADDITEMS:
                        handleAddItems();
                        break;

                    case GLOBAL: {
                        String module = readLine();
                        String name = readLine();
                        push(new GlobalRef(module, name));
                        break;
                    }

                    case STACK_GLOBAL: {
                        Object gname = pop();
                        Object gmodule = pop();
                        push(new GlobalRef(String.valueOf(gmodule), String.valueOf(gname)));
                        break;
                    }

                    case EXT1:
                        push(new ExtRef(dis.readUnsignedByte()));
                        break;

                    case EXT2:
                        push(new ExtRef(readUnsignedShortLE()));
                        break;

                    case EXT4:
                        push(new ExtRef(readIntLE()));
                        break;

                    case INST: {
                        String module = readLine();
                        String name = readLine();
                        List<Object> args = popMark();
                        push(buildReduceObject(new GlobalRef(module, name), args, null));
                        break;
                    }

                    case OBJ: {
                        List<Object> items = popMark();
                        if (items.isEmpty()) {
                            throw new TorchScriptImportException("Pickle OBJ opcode with empty mark frame");
                        }
                        Object cls = items.get(0);
                        List<Object> args = new ArrayList<>(items.subList(1, items.size()));
                        push(buildReduceObject(cls, args, null));
                        break;
                    }

                    case REDUCE: {
                        Object args = pop();
                        Object callable = pop();
                        push(buildReduceObject(callable, args, null));
                        break;
                    }

                    case NEWOBJ: {
                        Object nargs = pop();
                        Object ncls = pop();
                        push(buildReduceObject(ncls, nargs, null));
                        break;
                    }

                    case NEWOBJ_EX: {
                        Object kwargs = pop();
                        Object neargs = pop();
                        Object necls = pop();
                        push(buildReduceObject(necls, neargs, kwargs));
                        break;
                    }

                    case BUILD:
                        handleBuild();
                        break;

                    case GET: {
                        int gidx = parseMemoIndex(readLine(), "GET");
                        push(getMemo(gidx));
                        break;
                    }

                    case BINGET: {
                        int idx = dis.readUnsignedByte();
                        push(getMemo(idx));
                        break;
                    }

                    case LONG_BINGET: {
                        int lidx = readIntLE();
                        push(getMemo(lidx));
                        break;
                    }

                    case PUT: {
                        int pidx = parseMemoIndex(readLine(), "PUT");
                        memo.put(pidx, peek());
                        break;
                    }

                    case BINPUT: {
                        int pidx = dis.readUnsignedByte();
                        memo.put(pidx, peek());
                        break;
                    }

                    case LONG_BINPUT: {
                        int lpidx = readIntLE();
                        memo.put(lpidx, peek());
                        break;
                    }

                    case MEMOIZE:
                        memo.put(memo.size(), peek());
                        break;

                    case PERSID:
                        push(new PersistentId(readLine()));
                        break;

                    case BINPERSID: {
                        Object pid = pop();
                        push(new PersistentId(pid));
                        break;
                    }

                    default:
                        throw new TorchScriptImportException(
                                "Unsupported pickle opcode: 0x" + Integer.toHexString(opcode & 0xFF));
                }
            }
        }

        private Object getMemo(int index) throws TorchScriptImportException {
            if (!memo.containsKey(index)) {
                throw new TorchScriptImportException("Pickle memo index not found: " + index);
            }
            return memo.get(index);
        }

        @SuppressWarnings("unchecked")
        private Object buildReduceObject(Object callable, Object args, Object kwargs) {
            // Materialize collections.OrderedDict directly as a LinkedHashMap so SETITEM/SETITEMS
            // and downstream PyTorch state_dict / _parameters / _buffers / _modules traversal
            // work seamlessly without losing entries.
            if (callable instanceof GlobalRef) {
                GlobalRef ref = (GlobalRef) callable;
                if ("collections".equals(ref.module) && "OrderedDict".equals(ref.name)) {
                    Map<Object, Object> ordered = new LinkedHashMap<>();
                    populateOrderedDict(ordered, args);
                    return ordered;
                }
                if (("builtins".equals(ref.module) || "__builtin__".equals(ref.module))
                        && "slice".equals(ref.name)) {
                    return new ReduceResult(callable, args, kwargs);
                }
                if ("_codecs".equals(ref.module) && "encode".equals(ref.name) && args instanceof List) {
                    List<?> argList = (List<?>) args;
                    if (!argList.isEmpty() && argList.get(0) instanceof String) {
                        String s = (String) argList.get(0);
                        String encoding = argList.size() > 1 ? String.valueOf(argList.get(1)) : "latin1";
                        if ("latin1".equalsIgnoreCase(encoding) || "latin-1".equalsIgnoreCase(encoding)) {
                            return s.getBytes(StandardCharsets.ISO_8859_1);
                        }
                        return s.getBytes(StandardCharsets.UTF_8);
                    }
                }
            }
            return new ReduceResult(callable, args, kwargs);
        }

        private void populateOrderedDict(Map<Object, Object> target, Object args) {
            if (!(args instanceof List)) {
                return;
            }
            List<?> argList = (List<?>) args;
            if (argList.isEmpty()) {
                return;
            }
            Object first = argList.get(0);
            if (first instanceof Map) {
                target.putAll((Map<?, ?>) first);
            } else if (first instanceof List) {
                for (Object entry : (List<?>) first) {
                    if (entry instanceof List) {
                        List<?> pair = (List<?>) entry;
                        if (pair.size() >= 2) {
                            target.put(pair.get(0), pair.get(1));
                        }
                    }
                }
            }
        }

        @SuppressWarnings("unchecked")
        private void handleBuild() throws TorchScriptImportException {
            Object state = pop();
            Object inst = peek();
            if (inst instanceof ReduceResult) {
                ((ReduceResult) inst).applyState(state);
            } else if (inst instanceof Map && state instanceof Map) {
                ((Map<Object, Object>) inst).putAll((Map<?, ?>) state);
            }
        }

        private byte[] readBytes(int length) throws IOException {
            byte[] bytes = new byte[length];
            dis.readFully(bytes);
            return bytes;
        }

        private int readValidatedLength(int len, String opName) throws TorchScriptImportException {
            if (len < 0 || len > MAX_PAYLOAD_BYTES) {
                throw new TorchScriptImportException("Invalid " + opName + " length: " + len);
            }
            return len;
        }

        private int readValidatedUnsignedIntLength(int rawLen, String opName) throws TorchScriptImportException {
            long unsigned = Integer.toUnsignedLong(rawLen);
            if (unsigned > MAX_PAYLOAD_BYTES) {
                throw new TorchScriptImportException("Invalid " + opName + " length: " + unsigned);
            }
            return (int) unsigned;
        }

        private int readValidatedLongLength(long len, String opName) throws TorchScriptImportException {
            if (len < 0 || len > MAX_PAYLOAD_BYTES) {
                throw new TorchScriptImportException("Invalid " + opName + " length: " + len);
            }
            return (int) len;
        }

        private int readIntLE() throws IOException {
            byte[] bytes = new byte[4];
            dis.readFully(bytes);
            return ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN).getInt();
        }

        private int readUnsignedShortLE() throws IOException {
            byte[] bytes = new byte[2];
            dis.readFully(bytes);
            return ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN).getShort() & 0xFFFF;
        }

        private long readLongLE() throws IOException {
            byte[] bytes = new byte[8];
            dis.readFully(bytes);
            return ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN).getLong();
        }

        private double readDoubleBE() throws IOException {
            byte[] bytes = new byte[8];
            dis.readFully(bytes);
            return ByteBuffer.wrap(bytes).order(ByteOrder.BIG_ENDIAN).getDouble();
        }

        /**
         * Decode a signed little-endian two's-complement integer (LONG1 / LONG4).
         * Returns a {@link Long} when the value fits in signed 64-bit range, or
         * {@link BigInteger} for wider Python integers.
         */
        private Number readSignedLittleEndianInteger(int len) throws IOException {
            if (len == 0) {
                return 0L;
            }
            byte[] le = new byte[len];
            dis.readFully(le);
            byte[] be = new byte[len];
            for (int i = 0; i < len; i++) {
                be[i] = le[len - 1 - i];
            }
            BigInteger bi = new BigInteger(be);
            if (bi.bitLength() < 64) {
                return bi.longValue();
            }
            return bi;
        }

        private Object parseTextInt(String line) throws TorchScriptImportException {
            if ("00".equals(line)) {
                return Boolean.FALSE;
            }
            if ("01".equals(line)) {
                return Boolean.TRUE;
            }
            return parseTextLong(line);
        }

        private Number parseTextLong(String line) throws TorchScriptImportException {
            String trimmed = line.endsWith("L") || line.endsWith("l")
                    ? line.substring(0, line.length() - 1)
                    : line;
            try {
                return Long.parseLong(trimmed);
            } catch (NumberFormatException e) {
                try {
                    return new BigInteger(trimmed);
                } catch (NumberFormatException ex) {
                    throw new TorchScriptImportException("Invalid pickle integer literal: " + line, ex);
                }
            }
        }

        private double parseTextFloat(String line) throws TorchScriptImportException {
            String lower = line.trim().toLowerCase();
            if ("nan".equals(lower)) {
                return Double.NaN;
            }
            if ("inf".equals(lower) || "+inf".equals(lower)) {
                return Double.POSITIVE_INFINITY;
            }
            if ("-inf".equals(lower)) {
                return Double.NEGATIVE_INFINITY;
            }
            try {
                return Double.parseDouble(line.trim());
            } catch (NumberFormatException e) {
                throw new TorchScriptImportException("Invalid pickle float literal: " + line, e);
            }
        }

        private int parseMemoIndex(String line, String opName) throws TorchScriptImportException {
            try {
                return Integer.parseInt(line.trim());
            } catch (NumberFormatException e) {
                throw new TorchScriptImportException("Invalid pickle " + opName + " index: " + line, e);
            }
        }

        private String readLine() throws IOException {
            ByteArrayOutputStream baos = new ByteArrayOutputStream();
            int b;
            while ((b = dis.read()) != -1 && b != '\n') {
                baos.write(b);
            }
            if (b == -1 && baos.size() == 0) {
                throw new EOFException("Unexpected EOF while reading pickle line");
            }
            byte[] raw = baos.toByteArray();
            int len = raw.length;
            if (len > 0 && raw[len - 1] == '\r') {
                len--;
            }
            return new String(raw, 0, len, StandardCharsets.ISO_8859_1);
        }

        private String unescapePythonString(String repr) {
            if (repr.length() >= 2) {
                char first = repr.charAt(0);
                char last = repr.charAt(repr.length() - 1);
                if ((first == '\'' && last == '\'') || (first == '"' && last == '"')) {
                    repr = repr.substring(1, repr.length() - 1);
                }
            }
            StringBuilder sb = new StringBuilder(repr.length());
            for (int i = 0; i < repr.length(); i++) {
                char c = repr.charAt(i);
                if (c == '\\' && i + 1 < repr.length()) {
                    char next = repr.charAt(++i);
                    switch (next) {
                        case 'n': sb.append('\n'); break;
                        case 'r': sb.append('\r'); break;
                        case 't': sb.append('\t'); break;
                        case '\\': sb.append('\\'); break;
                        case '\'': sb.append('\''); break;
                        case '"': sb.append('"'); break;
                        case 'x':
                            if (i + 2 < repr.length()) {
                                int hex = Integer.parseInt(repr.substring(i + 1, i + 3), 16);
                                sb.append((char) hex);
                                i += 2;
                            } else {
                                sb.append("\\x");
                            }
                            break;
                        default:
                            sb.append(next);
                            break;
                    }
                } else {
                    sb.append(c);
                }
            }
            return sb.toString();
        }

        private String unescapeRawUnicode(String raw) {
            StringBuilder sb = new StringBuilder(raw.length());
            for (int i = 0; i < raw.length(); i++) {
                char c = raw.charAt(i);
                if (c == '\\' && i + 1 < raw.length()) {
                    char next = raw.charAt(i + 1);
                    if (next == 'u' && i + 5 < raw.length()) {
                        int cp = Integer.parseInt(raw.substring(i + 2, i + 6), 16);
                        sb.append((char) cp);
                        i += 5;
                        continue;
                    } else if (next == 'U' && i + 9 < raw.length()) {
                        int cp = Integer.parseInt(raw.substring(i + 2, i + 10), 16);
                        sb.appendCodePoint(cp);
                        i += 9;
                        continue;
                    }
                }
                sb.append(c);
            }
            return sb.toString();
        }

        private List<Object> popMark() throws TorchScriptImportException {
            if (marks.isEmpty()) {
                throw new TorchScriptImportException("Pickle mark stack underflow");
            }
            int markIdx = marks.pop();
            if (markIdx > stack.size()) {
                throw new TorchScriptImportException("Invalid pickle mark index: " + markIdx);
            }
            List<Object> sub = stack.subList(markIdx, stack.size());
            List<Object> items = new ArrayList<>(sub);
            sub.clear();
            return items;
        }

        private void handleDict() throws TorchScriptImportException {
            List<Object> items = popMark();
            if ((items.size() & 1) != 0) {
                throw new TorchScriptImportException("Pickle DICT opcode has odd item count: " + items.size());
            }
            Map<Object, Object> dict = new LinkedHashMap<>();
            for (int i = 0; i < items.size(); i += 2) {
                dict.put(items.get(i), items.get(i + 1));
            }
            push(dict);
        }

        @SuppressWarnings("unchecked")
        private void handleAppend() throws TorchScriptImportException {
            Object item = pop();
            Object target = peek();
            if (target instanceof List) {
                ((List<Object>) target).add(item);
            } else if (target instanceof ReduceResult) {
                ((ReduceResult) target).addListItem(item);
            }
        }

        @SuppressWarnings("unchecked")
        private void handleAppends() throws TorchScriptImportException {
            List<Object> items = popMark();
            Object target = peek();
            if (target instanceof List) {
                ((List<Object>) target).addAll(items);
            } else if (target instanceof ReduceResult) {
                ((ReduceResult) target).addListItems(items);
            }
        }

        @SuppressWarnings("unchecked")
        private void handleSetItem() throws TorchScriptImportException {
            Object value = pop();
            Object key = pop();
            Object target = peek();
            if (target instanceof Map) {
                ((Map<Object, Object>) target).put(key, value);
            } else if (target instanceof ReduceResult) {
                ((ReduceResult) target).putDictItem(key, value);
            }
        }

        @SuppressWarnings("unchecked")
        private void handleSetItems() throws TorchScriptImportException {
            List<Object> items = popMark();
            if ((items.size() & 1) != 0) {
                throw new TorchScriptImportException("Pickle SETITEMS opcode has odd item count: " + items.size());
            }
            Object target = peek();
            if (target instanceof Map) {
                Map<Object, Object> map = (Map<Object, Object>) target;
                for (int i = 0; i < items.size(); i += 2) {
                    map.put(items.get(i), items.get(i + 1));
                }
            } else if (target instanceof ReduceResult) {
                ReduceResult rr = (ReduceResult) target;
                for (int i = 0; i < items.size(); i += 2) {
                    rr.putDictItem(items.get(i), items.get(i + 1));
                }
            }
        }

        @SuppressWarnings("unchecked")
        private void handleAddItems() throws TorchScriptImportException {
            List<Object> items = popMark();
            Object target = peek();
            if (target instanceof Set) {
                ((Set<Object>) target).addAll(items);
            } else if (target instanceof ReduceResult) {
                ((ReduceResult) target).addListItems(items);
            }
        }
    }

    /**
     * Represents a Python global reference (module + name).
     */
    public static class GlobalRef {
        public final String module;
        public final String name;

        public GlobalRef(String module, String name) {
            this.module = module;
            this.name = name;
        }

        @Override
        public String toString() {
            return module + "." + name;
        }
    }

    /**
     * Represents a pickle extension registry reference (EXT1/EXT2/EXT4).
     */
    public static class ExtRef {
        public final int code;

        public ExtRef(int code) {
            this.code = code;
        }

        @Override
        public String toString() {
            return "ExtRef(" + code + ")";
        }
    }

    /**
     * Represents a protocol 5 out-of-band buffer marker (NEXT_BUFFER).
     */
    public static class OutOfBandBuffer {
        @Override
        public String toString() {
            return "OutOfBandBuffer";
        }
    }

    /**
     * Represents a REDUCE / NEWOBJ / NEWOBJ_EX / INST / OBJ result,
     * preserving constructor args, kwargs, BUILD state, and any dict/list mutations.
     */
    public static class ReduceResult {
        public final Object callable;
        public final Object args;
        public final Object kwargs;
        private Object state;
        private Map<Object, Object> dictItems;
        private List<Object> listItems;

        public ReduceResult(Object callable, Object args) {
            this(callable, args, null);
        }

        public ReduceResult(Object callable, Object args, Object kwargs) {
            this.callable = callable;
            this.args = args;
            this.kwargs = kwargs;
        }

        public void setState(Object state) {
            this.state = state;
        }

        /**
         * Apply a BUILD opcode state. Supports direct maps, Python's 2-tuple
         * {@code (dict_state, slot_state)} convention, and arbitrary state objects.
         */
        @SuppressWarnings("unchecked")
        public void applyState(Object newState) {
            if (newState == null) {
                return;
            }
            if (this.state == null) {
                this.state = newState;
            } else if (this.state instanceof Map && newState instanceof Map) {
                ((Map<Object, Object>) this.state).putAll((Map<?, ?>) newState);
            } else {
                this.state = newState;
            }
        }

        public Object getState() {
            return state;
        }

        /**
         * Extract a merged attribute map from BUILD state (handling both plain Map and
         * Python's 2-tuple {@code (dictState, slotState)}) plus any SETITEM entries.
         */
        public Map<Object, Object> getStateAsMap() {
            Map<Object, Object> merged = new LinkedHashMap<>();
            if (state instanceof Map) {
                merged.putAll((Map<?, ?>) state);
            } else if (state instanceof List) {
                List<?> tuple = (List<?>) state;
                for (Object part : tuple) {
                    if (part instanceof Map) {
                        merged.putAll((Map<?, ?>) part);
                    }
                }
            }
            if (dictItems != null) {
                merged.putAll(dictItems);
            }
            return merged;
        }

        public void putDictItem(Object key, Object value) {
            if (dictItems == null) {
                dictItems = new LinkedHashMap<>();
            }
            dictItems.put(key, value);
        }

        public Map<Object, Object> getDictItems() {
            return dictItems != null ? dictItems : Collections.emptyMap();
        }

        public void addListItem(Object item) {
            if (listItems == null) {
                listItems = new ArrayList<>();
            }
            listItems.add(item);
        }

        public void addListItems(List<Object> items) {
            if (listItems == null) {
                listItems = new ArrayList<>();
            }
            listItems.addAll(items);
        }

        public List<Object> getListItems() {
            return listItems != null ? listItems : Collections.emptyList();
        }

        @Override
        public String toString() {
            return callable + "(" + args + ")";
        }
    }

    /**
     * Represents a persistent ID reference (PERSID / BINPERSID).
     */
    public static class PersistentId {
        public final Object id;

        public PersistentId(Object id) {
            this.id = id;
        }

        @Override
        public String toString() {
            return "PersistentId(" + id + ")";
        }
    }
}
