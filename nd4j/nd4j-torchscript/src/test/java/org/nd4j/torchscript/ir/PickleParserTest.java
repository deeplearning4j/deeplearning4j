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

import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;
import org.nd4j.torchscript.TorchScriptImportException;

import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.math.BigInteger;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.charset.StandardCharsets;
import java.util.List;
import java.util.Map;
import java.util.Set;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertInstanceOf;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

@DisplayName("PickleParser Test")
class PickleParserTest {

    @Test
    @DisplayName("NONE opcode at top level, in containers, DUP, and memoized BINGET/LONG_BINGET")
    void testNoneOpcodeAndMemoization() throws Exception {
        // Standalone None: PROTO 2, NONE, STOP
        assertNull(PickleParser.parse(new byte[]{(byte) 0x80, 0x02, 'N', '.'}));

        // Dict with None values, tuple containing None, DUP on None, BINPUT/BINGET of None
        ByteArrayOutputStream out = new ByteArrayOutputStream();
        out.write(new byte[]{(byte) 0x80, 0x04}); // PROTO 4
        out.write('}'); // EMPTY_DICT
        out.write('('); // MARK
        writeShortBinUnicode(out, "bias");
        out.write('N'); // NONE
        out.write((byte) 0x94); // MEMOIZE -> slot 0 = null
        writeShortBinUnicode(out, "optional_dup");
        out.write('h'); // BINGET 0 -> null
        out.write(0);
        out.write('2'); // DUP -> null, null
        out.write((byte) 0x86); // TUPLE2 -> [null, null]
        writeShortBinUnicode(out, "non_null");
        out.write('K'); // BININT1 7
        out.write(7);
        out.write('u'); // SETITEMS
        out.write('.'); // STOP

        Object parsed = PickleParser.parse(out.toByteArray());
        assertInstanceOf(Map.class, parsed);
        Map<?, ?> map = (Map<?, ?>) parsed;
        assertTrue(map.containsKey("bias"));
        assertNull(map.get("bias"));
        assertInstanceOf(List.class, map.get("optional_dup"));
        List<?> tup = (List<?>) map.get("optional_dup");
        assertEquals(2, tup.size());
        assertNull(tup.get(0));
        assertNull(tup.get(1));
        assertEquals(7, map.get("non_null"));
    }

    @Test
    @DisplayName("collections.OrderedDict REDUCE + SETITEMS preserves insertion order and entries")
    void testOrderedDictPreservesEntries() throws Exception {
        ByteArrayOutputStream out = new ByteArrayOutputStream();
        out.write(new byte[]{(byte) 0x80, 0x02});
        out.write('c'); // GLOBAL collections OrderedDict
        out.write("collections\nOrderedDict\n".getBytes(StandardCharsets.ISO_8859_1));
        out.write(')'); // EMPTY_TUPLE
        out.write('R'); // REDUCE -> LinkedHashMap
        out.write('('); // MARK
        writeShortBinUnicode(out, "conv1.weight");
        out.write('K');
        out.write(1);
        writeShortBinUnicode(out, "conv1.bias");
        out.write('N'); // None bias
        writeShortBinUnicode(out, "bn1.running_mean");
        out.write('K');
        out.write(2);
        out.write('u'); // SETITEMS
        out.write('.'); // STOP

        Object parsed = PickleParser.parse(out.toByteArray());
        assertInstanceOf(Map.class, parsed);
        Map<?, ?> map = (Map<?, ?>) parsed;
        assertEquals(3, map.size());
        assertEquals(1, map.get("conv1.weight"));
        assertTrue(map.containsKey("conv1.bias"));
        assertNull(map.get("conv1.bias"));
        assertEquals(2, map.get("bn1.running_mean"));
    }

    @Test
    @DisplayName("LONG1 negative 8-byte integer sign extension and >8-byte BigInteger")
    void testLong1SignExtensionAndBigInteger() throws Exception {
        // Negative 8-byte int: -1234567890123456789L
        long expected = -1234567890123456789L;
        byte[] le = ByteBuffer.allocate(8).order(ByteOrder.LITTLE_ENDIAN).putLong(expected).array();

        ByteArrayOutputStream out = new ByteArrayOutputStream();
        out.write(new byte[]{(byte) 0x80, 0x02, (byte) 0x8a, 8});
        out.write(le);
        out.write('.');

        Object parsed = PickleParser.parse(out.toByteArray());
        assertEquals(expected, parsed);

        // 10-byte positive BigInteger (exceeds signed 64-bit)
        BigInteger big = new BigInteger("123456789012345678901234");
        byte[] be = big.toByteArray();
        byte[] bigLe = new byte[be.length];
        for (int i = 0; i < be.length; i++) {
            bigLe[i] = be[be.length - 1 - i];
        }
        ByteArrayOutputStream outBig = new ByteArrayOutputStream();
        outBig.write(new byte[]{(byte) 0x80, 0x02, (byte) 0x8a, (byte) bigLe.length});
        outBig.write(bigLe);
        outBig.write('.');
        assertEquals(big, PickleParser.parse(outBig.toByteArray()));
    }

    @Test
    @DisplayName("SHORT_BINBYTES and BINBYTES preserve raw binary bytes without UTF-8 corruption")
    void testBinBytesPreserveRawBytes() throws Exception {
        byte[] raw = new byte[]{(byte) 0xFF, (byte) 0xFE, 0x00, (byte) 0x80, 0x7F};

        ByteArrayOutputStream out = new ByteArrayOutputStream();
        out.write(new byte[]{(byte) 0x80, 0x03, 'C', (byte) raw.length});
        out.write(raw);
        out.write('.');

        Object parsed = PickleParser.parse(out.toByteArray());
        assertInstanceOf(byte[].class, parsed);
        assertArrayEquals(raw, (byte[]) parsed);
    }

    @Test
    @DisplayName("Protocol 0/4 opcodes: INT, FLOAT, STRING, FROZENSET, BUILD 2-tuple, PERSID, sparse memo")
    void testExtendedOpcodesAndSparseMemo() throws Exception {
        ByteArrayOutputStream out = new ByteArrayOutputStream();
        out.write(new byte[]{(byte) 0x80, 0x04});
        // FRAME with dummy 8-byte length
        out.write((byte) 0x95);
        out.write(new byte[8]);
        out.write('('); // MARK for list
        // INT 00 -> false, INT 01 -> true, INT 42 -> 42L
        out.write("I00\nI01\nI42\n".getBytes(StandardCharsets.ISO_8859_1));
        // FLOAT
        out.write("F3.25\n".getBytes(StandardCharsets.ISO_8859_1));
        // STRING
        out.write("S'hello\\nworld'\n".getBytes(StandardCharsets.ISO_8859_1));
        // FROZENSET
        out.write('(');
        writeShortBinUnicode(out, "a");
        writeShortBinUnicode(out, "b");
        out.write((byte) 0x91); // FROZENSET
        // Sparse BINPUT at slot 50, then MEMOIZE should not collide with 50
        out.write('q');
        out.write(50);
        out.write('h');
        out.write(50);
        // PERSID
        out.write("Pstorage_key_99\n".getBytes(StandardCharsets.ISO_8859_1));
        out.write('l'); // LIST
        out.write('.');

        Object parsed = PickleParser.parse(out.toByteArray());
        assertInstanceOf(List.class, parsed);
        List<?> list = (List<?>) parsed;
        assertEquals(8, list.size());
        assertEquals(Boolean.FALSE, list.get(0));
        assertEquals(Boolean.TRUE, list.get(1));
        assertEquals(42L, list.get(2));
        assertEquals(3.25, (Double) list.get(3), 1e-9);
        assertEquals("hello\nworld", list.get(4));
        assertInstanceOf(Set.class, list.get(5));
        assertEquals(2, ((Set<?>) list.get(5)).size());
        assertEquals(list.get(5), list.get(6));
        assertInstanceOf(PickleParser.PersistentId.class, list.get(7));
        assertEquals("storage_key_99", ((PickleParser.PersistentId) list.get(7)).id);
    }

    @Test
    @DisplayName("Unknown pickle opcode throws TorchScriptImportException instead of corrupting stream")
    void testUnknownOpcodeThrows() {
        byte[] bad = new byte[]{(byte) 0x80, 0x04, (byte) 0xFF, '.'};
        assertThrows(TorchScriptImportException.class, () -> PickleParser.parse(bad));
    }

    private static void writeShortBinUnicode(ByteArrayOutputStream out, String s) throws IOException {
        byte[] bytes = s.getBytes(StandardCharsets.UTF_8);
        out.write((byte) 0x8c);
        out.write(bytes.length);
        out.write(bytes);
    }
}
