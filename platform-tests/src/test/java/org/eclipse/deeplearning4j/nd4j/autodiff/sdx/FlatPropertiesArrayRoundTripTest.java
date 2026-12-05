/*
 * This program and the accompanying materials are made available under the
 * terms of the Apache License, Version 2.0 which is available at
 * https://www.apache.org/licenses/LICENSE-2.0.
 * See the NOTICE file distributed with this work for copyright ownership.
 * SPDX-License-Identifier: Apache-2.0
 */
package org.eclipse.deeplearning4j.nd4j.autodiff.sdx;

import com.google.flatbuffers.FlatBufferBuilder;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import org.nd4j.autodiff.functions.DifferentialFunction;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.serde.FlatBuffersMapper;
import org.nd4j.autodiff.samediff.serde.SDZSerializer;
import org.nd4j.common.tests.BaseND4JTest;
import org.nd4j.graph.FlatNode;
import org.nd4j.graph.FlatProperties;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.ScalarOp;
import org.nd4j.linalg.factory.Nd4j;

import java.io.File;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Collections;
import java.util.HashMap;
import java.util.List;
import java.util.Map;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * INDArray values carried by a FlatNode must come back as written: op properties holding an INDArray or an
 * INDArray[] (FlatBuffersMapper property mapping), and a ScalarOp's scalar operand of any rank.
 */
public class FlatPropertiesArrayRoundTripTest extends BaseND4JTest {

    @TempDir
    Path tempDir;

    @Override
    public long getTimeoutMilliseconds() {
        return 60_000L;
    }

    /** The properties written by FlatBuffersMapper for {@code properties}, read back through a FlatNode. */
    private static Map<String, Object> roundTrip(Map<String, Object> properties) {
        FlatBufferBuilder fbb = new FlatBufferBuilder(1024);
        int[] offsets = FlatBuffersMapper.mapFunctionPropertiesToFlatProperties(fbb, properties, false);
        assertEquals(properties.size(), offsets.length, "every property must be written");
        int vector = FlatNode.createPropertiesVector(fbb, offsets);
        FlatNode.startFlatNode(fbb);
        FlatNode.addProperties(fbb, vector);
        int node = FlatNode.endFlatNode(fbb);
        fbb.finish(node);
        FlatNode read = FlatNode.getRootAsFlatNode(fbb.dataBuffer());
        List<FlatProperties> list = new ArrayList<>();
        for (int i = 0; i < read.propertiesLength(); i++) {
            list.add(read.properties(i));
        }
        return FlatBuffersMapper.mapFlatPropertiesToFunctionProperties(list);
    }

    private static void assertSameArray(INDArray expected, Object actual, String label) {
        assertNotNull(actual, label + ": missing");
        assertTrue(actual instanceof INDArray, label + ": not an INDArray but " + actual.getClass());
        INDArray array = (INDArray) actual;
        assertEquals(expected.dataType(), array.dataType(), label + ": dtype");
        assertArrayEquals(expected.shape(), array.shape(), label + ": shape");
        assertArrayEquals(expected.castTo(DataType.DOUBLE).dup('c').data().asDouble(),
                array.castTo(DataType.DOUBLE).dup('c').data().asDouble(), 0.0, label + ": values");
    }

    @Test
    public void testSingleArrayPropertyRoundTrips() {
        INDArray c = Nd4j.create(new float[]{1, 2, 3, 4, 5, 6}, new long[]{2, 3}, 'c');
        INDArray f = Nd4j.create(new float[]{1, 2, 3, 4, 5, 6}, new long[]{2, 3}, 'f');
        Map<String, Object> properties = new HashMap<>();
        properties.put("c", c);
        properties.put("f", f);
        Map<String, Object> back = roundTrip(properties);
        assertSameArray(c, back.get("c"), "INDArray property, c order");
        assertSameArray(f, back.get("f"), "INDArray property, f order");
    }

    @Test
    public void testArrayOfArraysPropertyRoundTrips() {
        INDArray[] arrays = {
                Nd4j.create(new float[]{1, 2, 3, 4, 5, 6}, new long[]{2, 3}, 'c'),
                Nd4j.createFromArray(7, 8, 9, 10),
                Nd4j.scalar(11.5)
        };
        Map<String, Object> back = roundTrip(Collections.singletonMap("arrays", arrays));
        Object value = back.get("arrays");
        assertNotNull(value, "INDArray[] property: missing");
        assertTrue(value instanceof INDArray[], "INDArray[] property: not an INDArray[] but " + value.getClass());
        INDArray[] read = (INDArray[]) value;
        assertEquals(arrays.length, read.length, "INDArray[] property: length");
        for (int i = 0; i < arrays.length; i++) {
            assertSameArray(arrays[i], read[i], "INDArray[] property element " + i);
        }
    }

    @Test
    public void testArrayOfArraysPropertyKeepsNullElements() {
        INDArray first = Nd4j.create(new float[]{1, 2, 3, 4}, new long[]{2, 2}, 'c');
        INDArray last = Nd4j.createFromArray(5L, 6L, 7L);
        INDArray[] arrays = {first, null, last, null};
        Map<String, Object> back = roundTrip(Collections.singletonMap("arrays", arrays));
        Object value = back.get("arrays");
        assertNotNull(value, "INDArray[] property with null elements: missing");
        assertTrue(value instanceof INDArray[], "INDArray[] property: not an INDArray[] but " + value.getClass());
        INDArray[] read = (INDArray[]) value;
        assertEquals(arrays.length, read.length, "INDArray[] property: length");
        assertSameArray(first, read[0], "INDArray[] property element 0");
        assertNull(read[1], "INDArray[] property element 1 was null when written");
        assertSameArray(last, read[2], "INDArray[] property element 2");
        assertNull(read[3], "INDArray[] property element 3 was null when written");
    }

    @Test
    public void testRankOneScalarOpScalarSurvivesSaveLoad() throws Exception {
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.FLOAT, 2, 3);
        x.add("y", 2.0);
        DifferentialFunction op = sd.getVariableOutputOp("y");
        assertTrue(op instanceof ScalarOp, "fixture: y must be a ScalarOp output, was " + op);
        INDArray rankOne = Nd4j.createFromArray(2.5f); // shape [1]
        ((ScalarOp) op).setScalar(rankOne);
        assertArrayEquals(new long[]{1}, ((ScalarOp) op).scalar().shape(), "fixture: rank-1 scalar operand");

        File file = tempDir.resolve("rank-one-scalar.sdz").toFile();
        SameDiff loaded = null;
        try {
            SDZSerializer.save(sd, file, false, Collections.emptyMap());
            loaded = SDZSerializer.load(file, false);
            DifferentialFunction loadedOp = loaded.getVariableOutputOp("y");
            assertTrue(loadedOp instanceof ScalarOp, "loaded y must be a ScalarOp output, was " + loadedOp);
            assertSameArray(rankOne, ((ScalarOp) loadedOp).scalar(), "ScalarOp scalar");
        } finally {
            if (loaded != null) loaded.close();
            sd.close();
        }
    }
}
