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

package org.nd4j.torchscript.format;

import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import org.nd4j.torchscript.ir.TorchScriptGraph;
import org.nd4j.torchscript.ir.TorchScriptNode;

import java.io.ByteArrayOutputStream;
import java.io.File;
import java.io.FileOutputStream;
import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.charset.StandardCharsets;
import java.util.Arrays;
import java.util.Collections;
import java.util.List;
import java.util.zip.ZipEntry;
import java.util.zip.ZipOutputStream;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertTrue;

@DisplayName("TorchScriptReader and CodeParser Test")
class TorchScriptReaderTest {

    @TempDir
    File tempDir;

    @Test
    @DisplayName("Reads custom-prefixed .pt archive (lama/) with NONE args, 64-bit storage key, constants.pkl, and code/*.py")
    void testReadCustomPrefixArchiveWithNoneAndCode() throws Exception {
        File ptFile = createSyntheticLamaStyleArchive(new File(tempDir, "lama.pt"));

        // Must detect custom prefix "lama/data.pkl"
        assertEquals(TorchScriptFormat.TORCHSCRIPT_PT, TorchScriptFormatDetector.detect(ptFile));

        try (TorchScriptReader reader = new TorchScriptReader(ptFile)) {
            assertEquals("lama/", reader.getArchivePrefix());

            List<TorchScriptTensorInfo> tensors = reader.readTensorInfos();
            assertEquals(3, tensors.size());

            TorchScriptMetadata meta = reader.getMetadata();
            TorchScriptTensorInfo wInfo = meta.getTensor("conv1.weight");
            assertNotNull(wInfo);
            assertEquals(TorchScriptDataType.FLOAT32, wInfo.getDataType());
            assertArrayEquals(new long[]{2, 1, 1, 1}, wInfo.getShape());
            assertEquals("140234829104128", wInfo.getStorageKey());

            // Check strided/offset slice read (storageOffset=1 on a 3-float storage -> reads floats [1]=2.0, [2]=3.0)
            byte[] wBytes = reader.readTensorData(wInfo);
            assertEquals(8, wBytes.length);
            ByteBuffer bb = ByteBuffer.wrap(wBytes).order(ByteOrder.LITTLE_ENDIAN);
            assertEquals(2.0f, bb.getFloat(), 1e-6f);
            assertEquals(3.0f, bb.getFloat(), 1e-6f);

            // Check constants.pkl extraction
            TorchScriptTensorInfo c0 = meta.getTensor("CONSTANTS.c0");
            assertNotNull(c0);
            assertEquals(TorchScriptDataType.FLOAT16, c0.getDataType());
            assertArrayEquals(new long[]{1}, c0.getShape());

            // Check TorchScriptCodeParser parsed graph and inlined conv1.forward + folded bias==None & training==False
            TorchScriptGraph graph = meta.getGraph();
            assertNotNull(graph);
            assertEquals("MiniLama", graph.getName());
            assertEquals(1, graph.getInputs().size());
            assertEquals("x", graph.getInputs().get(0).getName());
            assertEquals(1, graph.getOutputs().size());
            assertTrue(graph.getNodeCount() >= 2);
            assertEquals("aten::_convolution", graph.getNodes().get(0).getOpType());
            assertEquals("aten::relu", graph.getNodes().get(1).getOpType());
        }
    }

    @Test
    @DisplayName("TorchScriptGraph.topologicalSort preserves full multi-hop DAG given in reverse order")
    void testTopologicalSortReverseOrder() {
        TorchScriptNode n3 = TorchScriptNode.builder()
                .name("n3").opType("aten::relu")
                .inputNames(Collections.singletonList("v2"))
                .outputNames(Collections.singletonList("v3"))
                .build();
        TorchScriptNode n2 = TorchScriptNode.builder()
                .name("n2").opType("aten::add")
                .inputNames(Arrays.asList("v1", "bias"))
                .outputNames(Collections.singletonList("v2"))
                .build();
        TorchScriptNode n1 = TorchScriptNode.builder()
                .name("n1").opType("aten::conv2d")
                .inputNames(Arrays.asList("x", "w"))
                .outputNames(Collections.singletonList("v1"))
                .build();

        TorchScriptGraph graph = TorchScriptGraph.builder()
                .nodes(Arrays.asList(n3, n2, n1))
                .build();

        List<TorchScriptNode> sorted = graph.topologicalSort();
        assertEquals(3, sorted.size());
        assertEquals("n1", sorted.get(0).getName());
        assertEquals("n2", sorted.get(1).getName());
        assertEquals("n3", sorted.get(2).getName());
    }

    private File createSyntheticLamaStyleArchive(File file) throws IOException {
        try (ZipOutputStream zos = new ZipOutputStream(new FileOutputStream(file))) {
            // byteorder
            writeEntry(zos, "lama/byteorder", "little".getBytes(StandardCharsets.UTF_8));

            // data/140234829104128: 3 floats [1.0, 2.0, 3.0]; tensor uses storageOffset=1, shape=[2,1,1,1]
            ByteBuffer storageBuf = ByteBuffer.allocate(12).order(ByteOrder.LITTLE_ENDIAN);
            storageBuf.putFloat(1.0f).putFloat(2.0f).putFloat(3.0f);
            writeEntry(zos, "lama/data/140234829104128", storageBuf.array());

            // data/1: 0-D scalar int64 num_batches_tracked
            ByteBuffer scalarBuf = ByteBuffer.allocate(8).order(ByteOrder.LITTLE_ENDIAN);
            scalarBuf.putLong(42L);
            writeEntry(zos, "lama/data/1", scalarBuf.array());

            // constants/0: 1 float16 value
            ByteBuffer fp16Buf = ByteBuffer.allocate(2).order(ByteOrder.LITTLE_ENDIAN);
            fp16Buf.putShort((short) 0x3C00); // 1.0 in IEEE 754 FP16
            writeEntry(zos, "lama/constants/0", fp16Buf.array());

            // data.pkl: __torch__.MiniLama with conv1 submodule (weight + bias=None) and num_batches_tracked
            writeEntry(zos, "lama/data.pkl", buildDataPkl());

            // constants.pkl: tuple of 1 FP16 tensor
            writeEntry(zos, "lama/constants.pkl", buildConstantsPkl());

            // code/__torch__.py & code/__torch__/conv.py
            String rootCode = ""
                    + "class MiniLama(Module):\n"
                    + "  __parameters__ = []\n"
                    + "  __buffers__ = []\n"
                    + "  training : bool\n"
                    + "  conv1 : __torch__.conv.Conv2d\n"
                    + "  def forward(self,\n"
                    + "    x: Tensor) -> Tensor:\n"
                    + "    conv1 = self.conv1\n"
                    + "    _0 = (conv1).forward(x, )\n"
                    + "    if self.training:\n"
                    + "      _1 = torch.dropout(_0, 0.5, True)\n"
                    + "    else:\n"
                    + "      _1 = torch.relu(_0)\n"
                    + "    return _1\n";
            writeEntry(zos, "lama/code/__torch__.py", rootCode.getBytes(StandardCharsets.UTF_8));

            String convCode = ""
                    + "class Conv2d(Module):\n"
                    + "  __parameters__ = [\"weight\", \"bias\", ]\n"
                    + "  __buffers__ = []\n"
                    + "  training : bool\n"
                    + "  weight : Tensor\n"
                    + "  bias : Optional[Tensor]\n"
                    + "  def forward(self, input: Tensor) -> Tensor:\n"
                    + "    weight = self.weight\n"
                    + "    bias = self.bias\n"
                    + "    _0 = torch._convolution(input, weight, bias, [1, 1], [0, 0], [1, 1], False, [0, 0], 1, False, False, True, True)\n"
                    + "    return _0\n";
            writeEntry(zos, "lama/code/__torch__/conv.py", convCode.getBytes(StandardCharsets.UTF_8));
        }
        return file;
    }

    private static byte[] buildDataPkl() throws IOException {
        ByteArrayOutputStream out = new ByteArrayOutputStream();
        out.write(new byte[]{(byte) 0x80, 0x02});
        // __torch__.MiniLama()
        writeGlobal(out, "__torch__", "MiniLama");
        out.write(')'); // EMPTY_TUPLE
        out.write((byte) 0x81); // NEWOBJ
        // State dict for MiniLama
        out.write('}');
        out.write('(');
        writeShortBinUnicode(out, "training");
        out.write((byte) 0x89); // False
        writeShortBinUnicode(out, "num_batches_tracked");
        writeRebuildTensorV2(out, "LongStorage", "1", 1, 0, new int[]{}, new int[]{}, false);
        writeShortBinUnicode(out, "conv1");
        // Submodule __torch__.conv.Conv2d
        writeGlobal(out, "__torch__.conv", "Conv2d");
        out.write(')');
        out.write((byte) 0x81);
        out.write('}');
        out.write('(');
        writeShortBinUnicode(out, "training");
        out.write((byte) 0x89);
        writeShortBinUnicode(out, "weight");
        writeRebuildTensorV2(out, "FloatStorage", "140234829104128", 3, 1,
                new int[]{2, 1, 1, 1}, new int[]{1, 1, 1, 1}, true);
        writeShortBinUnicode(out, "bias");
        out.write('N'); // Python None!
        out.write('u'); // SETITEMS for conv1
        out.write('b'); // BUILD conv1
        out.write('u'); // SETITEMS for MiniLama
        out.write('b'); // BUILD MiniLama
        out.write('.');
        return out.toByteArray();
    }

    private static byte[] buildConstantsPkl() throws IOException {
        ByteArrayOutputStream out = new ByteArrayOutputStream();
        out.write(new byte[]{(byte) 0x80, 0x02});
        writeRebuildTensorV2(out, "HalfStorage", "0", 1, 0, new int[]{1}, new int[]{1}, false);
        out.write((byte) 0x85); // TUPLE1
        out.write('.');
        return out.toByteArray();
    }

    private static void writeRebuildTensorV2(ByteArrayOutputStream out, String storageClass,
                                             String key, int numel, int storageOffset,
                                             int[] shape, int[] strides, boolean reqGrad) throws IOException {
        writeGlobal(out, "torch._utils", "_rebuild_tensor_v2");
        out.write('('); // MARK for args tuple
        // PersistentId(("storage", torch.<storageClass>, key, "cpu", numel))
        out.write('(');
        writeShortBinUnicode(out, "storage");
        writeGlobal(out, "torch", storageClass);
        writeShortBinUnicode(out, key);
        writeShortBinUnicode(out, "cpu");
        out.write('K');
        out.write(numel);
        out.write('t'); // TUPLE
        out.write('Q'); // BINPERSID
        // storage_offset
        out.write('K');
        out.write(storageOffset);
        // shape tuple
        writeIntTuple(out, shape);
        // stride tuple
        writeIntTuple(out, strides);
        // requires_grad
        out.write(reqGrad ? (byte) 0x88 : (byte) 0x89);
        // backward_hooks = OrderedDict()
        writeGlobal(out, "collections", "OrderedDict");
        out.write(')');
        out.write('R');
        out.write('t'); // TUPLE args
        out.write('R'); // REDUCE
    }

    private static void writeIntTuple(ByteArrayOutputStream out, int[] vals) {
        if (vals.length == 0) {
            out.write(')');
            return;
        }
        out.write('(');
        for (int v : vals) {
            out.write('K');
            out.write(v);
        }
        out.write('t');
    }

    private static void writeGlobal(ByteArrayOutputStream out, String mod, String name) throws IOException {
        out.write('c');
        out.write((mod + "\n" + name + "\n").getBytes(StandardCharsets.ISO_8859_1));
    }

    private static void writeShortBinUnicode(ByteArrayOutputStream out, String s) throws IOException {
        byte[] bytes = s.getBytes(StandardCharsets.UTF_8);
        out.write((byte) 0x8c);
        out.write(bytes.length);
        out.write(bytes);
    }

    private static void writeEntry(ZipOutputStream zos, String name, byte[] data) throws IOException {
        zos.putNextEntry(new ZipEntry(name));
        zos.write(data);
        zos.closeEntry();
    }
}
