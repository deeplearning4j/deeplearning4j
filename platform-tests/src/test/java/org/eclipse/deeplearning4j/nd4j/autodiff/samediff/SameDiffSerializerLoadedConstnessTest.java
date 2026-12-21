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
import org.nd4j.autodiff.samediff.VariableType;
import org.nd4j.autodiff.samediff.serde.SameDiffSerializer;
import org.nd4j.common.tests.tags.NativeTag;
import org.nd4j.common.tests.tags.TagNames;
import org.nd4j.linalg.BaseNd4jTestWithBackends;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.factory.Nd4jBackend;

import java.io.File;
import java.nio.file.Path;
import java.util.Collections;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Loaded weights must carry the same DataBuffer immutability contract whether the serializer
 * stored them inline (small) or appended them after the metadata (>= 1MB). Previously only the
 * inline path marked loaded arrays constant, so every large loaded VARIABLE (e.g. LLM MLP and
 * lm_head weights) looked mutable to immutability-keyed consumers such as the mixed-precision
 * matmul cast cache, which then re-cast those weights on every execution.
 */
@Tag(TagNames.FILE_IO)
@Tag(TagNames.SAMEDIFF)
@NativeTag
public class SameDiffSerializerLoadedConstnessTest extends BaseNd4jTestWithBackends {

    @TempDir
    Path testDir;

    @Override
    public char ordering() {
        return 'c';
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testLoadedArraysAreConstantRegardlessOfSerializedSize(Nd4jBackend backend) throws Exception {
        // 1024 x 1024 HALF = 2 MiB: above the 1 MiB append threshold -> appended manifest path.
        INDArray bigHalf = Nd4j.rand(DataType.FLOAT, 1024, 1024).castTo(DataType.HALF);
        // 16 x 16 HALF = 512 bytes: inline FlatBuffer path.
        INDArray smallHalf = Nd4j.rand(DataType.FLOAT, 16, 16).castTo(DataType.HALF);
        // 512 x 1024 FLOAT = 2 MiB CONSTANT: appended path for the CONSTANT holder too.
        INDArray bigConst = Nd4j.rand(DataType.FLOAT, 512, 1024);

        SameDiff sd = SameDiff.create();
        SDVariable in = sd.placeHolder("in", DataType.HALF, 1, 1024);
        SDVariable wBig = sd.var("wBig", bigHalf.dup());
        SDVariable wSmall = sd.var("wSmall", smallHalf.dup());
        SDVariable cBig = sd.constant("cBig", bigConst.dup());
        in.mmul("out", wBig);
        wSmall.add("smallOut", 1.0);
        cBig.add("constOut", 1.0);

        File baseFile = testDir.resolve("loaded-constness.sdnb").toFile();
        SameDiffSerializer.save(sd, baseFile, false, Collections.emptyMap());
        SameDiff loaded = SameDiffSerializer.load(baseFile, false);
        try {
            assertEquals(VariableType.VARIABLE, loaded.getVariable("wBig").getVariableType(),
                    "Loading must not change the variable type of an appended weight");
            assertEquals(VariableType.VARIABLE, loaded.getVariable("wSmall").getVariableType(),
                    "Loading must not change the variable type of an inline weight");
            assertEquals(VariableType.CONSTANT, loaded.getVariable("cBig").getVariableType(),
                    "Loading must not change the variable type of an appended constant");

            // Execute on GPU BEFORE any host readback so evicted-primary tensors run directly from device memory.
            INDArray sampleIn = Nd4j.rand(DataType.FLOAT, 1, 1024).castTo(DataType.HALF);
            INDArray expectedOut = sd.outputSingle(Collections.singletonMap("in", sampleIn), "out");
            INDArray actualOut = loaded.outputSingle(Collections.singletonMap("in", sampleIn), "out");
            assertEquals(expectedOut, actualOut,
                    "Loaded graph execution must match original graph after host-primary eviction");

            // Now verify transparent host readback re-materializes exact GPU bytes.
            INDArray loadedConst = loaded.getArrForVarName("cBig");
            float[] expectedFloats = bigConst.data().asFloat();
            float[] actualFloats = loadedConst.data().asFloat();
            assertEquals(expectedFloats.length, actualFloats.length);
            assertEquals(expectedFloats[0], actualFloats[0], 0.0f);
            assertEquals(expectedFloats[expectedFloats.length - 1], actualFloats[actualFloats.length - 1], 0.0f);

            assertLoadedImmutable(loaded, "wBig", bigHalf);
            assertLoadedImmutable(loaded, "wSmall", smallHalf);
            assertLoadedImmutable(loaded, "cBig", bigConst);
        } finally {
            loaded.close();
            sd.close();
        }
    }

    private static void assertLoadedImmutable(SameDiff loaded, String name, INDArray expected) {
        INDArray arr = loaded.getArrForVarName(name);
        assertNotNull(arr, "Loaded array missing for " + name);
        assertEquals(expected.dataType(), arr.dataType(), "dtype for " + name);
        assertEquals(expected, arr, "Loaded values must round-trip for " + name);
        assertNotNull(arr.data(), "Loaded data buffer missing for " + name);
        assertTrue(arr.data().isConstant(),
                "Loaded array '" + name + "' must have a constant DataBuffer independent of its serialized size");
        assertFalse(arr.closeable(), "Loaded array '" + name + "' must not be closeable by consumers");
    }
}
