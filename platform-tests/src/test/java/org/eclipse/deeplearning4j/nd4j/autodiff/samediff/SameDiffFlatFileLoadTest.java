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

package org.eclipse.deeplearning4j.nd4j.autodiff.samediff;

import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.io.TempDir;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.serde.SameDiffSerializer;
import org.nd4j.common.tests.tags.NativeTag;
import org.nd4j.common.tests.tags.TagNames;
import org.nd4j.linalg.BaseNd4jTestWithBackends;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.factory.Nd4jBackend;

import java.io.File;
import java.io.FileNotFoundException;
import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Arrays;

import static org.junit.jupiter.api.Assertions.*;

/**
 * {@link SameDiff#fromFlatFile(File)} reads SDNB files and, for files saved before SDNB, raw
 * FlatBuffers graphs. Only a file that is not SDNB may take the legacy path: an SDNB file that
 * fails to load must report the SDNB loader's error, not whatever the legacy parser makes of
 * its bytes.
 */
@Tag(TagNames.FILE_IO)
@Tag(TagNames.SAMEDIFF)
@NativeTag
public class SameDiffFlatFileLoadTest extends BaseNd4jTestWithBackends {

    @TempDir
    Path testDir;

    @Override
    public char ordering() {
        return 'c';
    }

    private static SameDiff smallGraph(INDArray weights) {
        SameDiff sd = SameDiff.create();
        SDVariable in = sd.placeHolder("in", DataType.FLOAT, -1, 4);
        SDVariable w = sd.var("w", weights);
        sd.mmul("out", in, w);
        return sd;
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testCorruptSdnbFileReportsTheSdnbError(Nd4jBackend backend) throws Exception {
        File file = testDir.resolve("corrupt.sdnb").toFile();
        try (SameDiff sd = smallGraph(Nd4j.rand(DataType.FLOAT, 4, 3))) {
            sd.asFlatFile(file);
        }
        assertTrue(SameDiffSerializer.isValidSdnbFile(file), "asFlatFile should write an SDNB file");

        // Keep the magic and the header but cut off everything after it, so the header points
        // at a manifest past the end of the file and the SDNB loader rejects it.
        byte[] saved = Files.readAllBytes(file.toPath());
        Files.write(file.toPath(), Arrays.copyOf(saved, 40));
        assertTrue(SameDiffSerializer.isValidSdnbFile(file), "the truncated file should still look like SDNB");

        IOException e = assertThrows(IOException.class, () -> SameDiff.fromFlatFile(file));
        assertTrue(e.getMessage().contains("Invalid header offsets/lengths"),
                "expected the SDNB loader's error, got: " + e);
        for (Throwable t = e; t != null; t = t.getCause()) {
            assertFalse(t instanceof IndexOutOfBoundsException,
                    "the SDNB file was re-parsed as a legacy FlatBuffers graph: " + e);
        }
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testLegacyFlatBuffersFileStillLoads(Nd4jBackend backend) throws Exception {
        File file = testDir.resolve("legacy.fb").toFile();
        INDArray weights = Nd4j.rand(DataType.FLOAT, 4, 3);
        // Closing the graph closes the arrays it holds, weights included.
        INDArray expected = weights.dup();
        try (SameDiff sd = smallGraph(weights)) {
            ByteBuffer bb = sd.asFlatBuffers(true);
            byte[] bytes = new byte[bb.remaining()];
            bb.get(bytes);
            Files.write(file.toPath(), bytes);
        }
        assertFalse(SameDiffSerializer.isValidSdnbFile(file), "a raw FlatBuffers graph is not SDNB");

        try (SameDiff loaded = SameDiff.fromFlatFile(file)) {
            assertNotNull(loaded.getVariable("in"));
            assertNotNull(loaded.getVariable("out"));
            assertEquals(expected, loaded.getVariable("w").getArr());
        }
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testFileInNeitherFormatReportsBothFailures(Nd4jBackend backend) throws Exception {
        File file = testDir.resolve("garbage.bin").toFile();
        Files.write(file.toPath(), "this is not a model of any kind".getBytes(StandardCharsets.UTF_8));

        IOException e = assertThrows(IOException.class, () -> SameDiff.fromFlatFile(file));
        assertTrue(e.getMessage().contains("legacy FlatBuffers"), "expected the legacy-parse failure, got: " + e);
        assertNotNull(e.getCause(), "the legacy parser's exception should be the cause");
        assertEquals(1, e.getSuppressed().length, "the SDNB loader's rejection should be suppressed: " + e);
        assertTrue(e.getSuppressed()[0].getMessage().contains("not recognized as SDNB"),
                "expected the SDNB format rejection, got: " + e.getSuppressed()[0]);
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testMissingFileReportsFileNotFound(Nd4jBackend backend) {
        File file = testDir.resolve("missing.sdnb").toFile();
        assertThrows(FileNotFoundException.class, () -> SameDiff.fromFlatFile(file));
    }
}
