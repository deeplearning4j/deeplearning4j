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
package org.eclipse.deeplearning4j.model.download;

import com.sun.net.httpserver.HttpServer;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import org.nd4j.common.io.xet.XetChunkCache;
import org.nd4j.common.io.xet.XetDownloader;
import org.nd4j.common.io.xet.XorbDecoder;

import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.io.OutputStream;
import java.net.InetSocketAddress;
import java.net.URI;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.concurrent.Executors;
import java.util.concurrent.atomic.AtomicInteger;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

class XetDownloaderTest {

    private static final String FILE_ID = "0000000000000000000000000000000000000000000000000000000000000001";
    private static final String XORB_A = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";

    @Test
    void xorbDecoderRoundTripsNoneLz4AndBg4Lz4() throws Exception {
        byte[] raw = floatChunk(1024, 1.5f);
        byte[] eNone = XorbDecoder.encodeChunk(raw, XorbDecoder.COMPRESSION_NONE);
        byte[] eLz4 = XorbDecoder.encodeChunk(raw, XorbDecoder.COMPRESSION_LZ4);
        byte[] eBg4 = XorbDecoder.encodeChunk(raw, XorbDecoder.COMPRESSION_BG4_LZ4);

        assertTrue(eBg4.length < raw.length / 2);
        byte[] all = concat(eNone, eLz4, eBg4);

        byte[][] out = new byte[3][];
        XorbDecoder.decodeSerializedRange(all, 0, all.length, 0, 3, new XorbDecoder.ScratchBuffers(),
                (idx, data, off, len) -> {
                    out[idx] = new byte[len];
                    System.arraycopy(data, off, out[idx], 0, len);
                });
        assertArrayEquals(raw, out[0]);
        assertArrayEquals(raw, out[1]);
        assertArrayEquals(raw, out[2]);
    }

    @Test
    void downloadsV2MultipartAndServesSecondDownloadFromChunkCache(@TempDir Path tempDir) throws Exception {
        byte[] c0 = floatChunk(2048, 1.0f);
        byte[] c1 = "dl4j-xet-test-payload-".repeat(250).getBytes(StandardCharsets.UTF_8);
        byte[] c2 = floatChunk(2048, 2.0f);
        byte[] e0 = XorbDecoder.encodeChunk(c0, XorbDecoder.COMPRESSION_BG4_LZ4);
        byte[] e1 = XorbDecoder.encodeChunk(c1, XorbDecoder.COMPRESSION_LZ4);
        byte[] e2 = XorbDecoder.encodeChunk(c2, XorbDecoder.COMPRESSION_BG4_LZ4);
        byte[] xorbBytes = concat(e0, e1, e2);

        // File skips chunk 1 -> multi-range fetch [0,1) + [2,3)
        byte[] expected = concat(c0, c2);
        int r0End = e0.length - 1;
        int r1Start = e0.length + e1.length;
        int r1End = xorbBytes.length - 1;

        AtomicInteger cdnHits = new AtomicInteger();
        HttpServer server = HttpServer.create(new InetSocketAddress("127.0.0.1", 0), 0);
        server.setExecutor(Executors.newFixedThreadPool(4));
        int port = server.getAddress().getPort();
        String baseUrl = "http://127.0.0.1:" + port;

        server.createContext("/", exchange -> {
            String path = exchange.getRequestURI().getPath();
            if (path.equals("/org/dl4j-model/resolve/main/model.gguf")) {
                exchange.getResponseHeaders().add("X-Xet-Hash", FILE_ID);
                exchange.getResponseHeaders().add("X-Linked-Size", Integer.toString(expected.length));
                exchange.sendResponseHeaders(302, -1);
                exchange.close();
                return;
            }
            if (path.equals("/api/models/org/dl4j-model/xet-read-token/main")) {
                long exp = System.currentTimeMillis() / 1000L + 3600L;
                byte[] body = ("{\"accessToken\":\"dl4j_tok\",\"exp\":" + exp
                        + ",\"casUrl\":\"" + baseUrl + "/cas\"}").getBytes(StandardCharsets.UTF_8);
                exchange.sendResponseHeaders(200, body.length);
                try (OutputStream os = exchange.getResponseBody()) { os.write(body); }
                return;
            }
            if (path.equals("/cas/v2/reconstructions/" + FILE_ID)) {
                String json = "{"
                        + "\"offset_into_first_range\": 0,"
                        + "\"terms\": ["
                        + "  {\"hash\": \"" + XORB_A + "\", \"unpacked_length\": " + c0.length + ", \"range\": {\"start\": 0, \"end\": 1}},"
                        + "  {\"hash\": \"" + XORB_A + "\", \"unpacked_length\": " + c2.length + ", \"range\": {\"start\": 2, \"end\": 3}}"
                        + "],"
                        + "\"xorbs\": {\"" + XORB_A + "\": [{"
                        + "  \"url\": \"" + baseUrl + "/cdn/xorbA\","
                        + "  \"ranges\": ["
                        + "    {\"chunks\": {\"start\": 0, \"end\": 1}, \"bytes\": {\"start\": 0, \"end\": " + r0End + "}},"
                        + "    {\"chunks\": {\"start\": 2, \"end\": 3}, \"bytes\": {\"start\": " + r1Start + ", \"end\": " + r1End + "}}"
                        + "  ]"
                        + "}]}"
                        + "}";
                byte[] body = json.getBytes(StandardCharsets.UTF_8);
                exchange.sendResponseHeaders(200, body.length);
                try (OutputStream os = exchange.getResponseBody()) { os.write(body); }
                return;
            }
            if (path.equals("/cdn/xorbA")) {
                cdnHits.incrementAndGet();
                String boundary = "dl4j_bndry";
                ByteArrayOutputStream mp = new ByteArrayOutputStream();
                mp.write(("--" + boundary + "\r\nContent-Range: bytes 0-" + r0End + "/" + xorbBytes.length + "\r\n\r\n")
                        .getBytes(StandardCharsets.ISO_8859_1));
                mp.write(xorbBytes, 0, r0End + 1);
                mp.write(("\r\n--" + boundary + "\r\nContent-Range: bytes " + r1Start + "-" + r1End + "/" + xorbBytes.length + "\r\n\r\n")
                        .getBytes(StandardCharsets.ISO_8859_1));
                mp.write(xorbBytes, r1Start, r1End - r1Start + 1);
                mp.write(("\r\n--" + boundary + "--\r\n").getBytes(StandardCharsets.ISO_8859_1));
                byte[] body = mp.toByteArray();
                exchange.getResponseHeaders().add("Content-Type", "multipart/byteranges; boundary=" + boundary);
                exchange.sendResponseHeaders(206, body.length);
                try (OutputStream os = exchange.getResponseBody()) { os.write(body); }
                return;
            }
            exchange.sendResponseHeaders(404, -1);
            exchange.close();
        });
        server.start();

        String prevMin = System.getProperty(XetDownloader.XET_MIN_BYTES_PROP);
        System.setProperty(XetDownloader.XET_MIN_BYTES_PROP, "1024");
        try {
            XetChunkCache cache = new XetChunkCache(tempDir.resolve("dl4j-xet-cache"), 16L * 1024L * 1024L);
            XetDownloader dl = new XetDownloader(null, cache);
            URI uri = URI.create(baseUrl + "/org/dl4j-model/resolve/main/model.gguf");

            Path d1 = tempDir.resolve("m1.gguf");
            XetDownloader.DownloadOutcome o1 = dl.tryDownload(uri, d1, null, -1L, 4, null);
            assertTrue(o1.isUsedXet());
            assertArrayEquals(expected, Files.readAllBytes(d1));
            assertEquals(1, cdnHits.get());

            Path d2 = tempDir.resolve("m2.gguf");
            XetDownloader.DownloadOutcome o2 = dl.tryDownload(uri, d2, null, -1L, 4, null);
            assertTrue(o2.isUsedXet());
            assertArrayEquals(expected, Files.readAllBytes(d2));
            assertEquals(1, cdnHits.get(), "Second download must hit local XetChunkCache");
            assertEquals(0L, o2.getWireBytesFetched());
        } finally {
            if (prevMin == null) System.clearProperty(XetDownloader.XET_MIN_BYTES_PROP);
            else System.setProperty(XetDownloader.XET_MIN_BYTES_PROP, prevMin);
            server.stop(0);
        }
    }

    private static byte[] floatChunk(int numFloats, float base) {
        ByteBuffer bb = ByteBuffer.allocate(numFloats * 4).order(ByteOrder.LITTLE_ENDIAN);
        for (int i = 0; i < numFloats; i++) {
            bb.putFloat(base + (i % 32) * 0.001f);
        }
        return bb.array();
    }

    private static byte[] concat(byte[]... parts) throws IOException {
        ByteArrayOutputStream out = new ByteArrayOutputStream();
        for (byte[] p : parts) {
            out.write(p);
        }
        return out.toByteArray();
    }
}
