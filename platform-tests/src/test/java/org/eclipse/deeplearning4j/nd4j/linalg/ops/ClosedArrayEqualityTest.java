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
package org.eclipse.deeplearning4j.nd4j.linalg.ops;

import org.junit.jupiter.api.Tag;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.common.tests.tags.NativeTag;
import org.nd4j.common.tests.tags.TagNames;
import org.nd4j.linalg.BaseNd4jTestWithBackends;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.dataset.MultiDataSet;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.factory.Nd4jBackend;

import java.io.ByteArrayInputStream;
import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.atomic.AtomicReference;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Array equality where arrays may be closed or the comparison partner may be missing.
 * <ul>
 * <li>A closed array equals itself, so a collection finds and removes that instance; equals compared values first and
 * threw on the closed array.</li>
 * <li>A MultiDataSet null mask, written as a placeholder array, loads back as null on a thread that never saved: the
 * placeholder it was compared with lived in a ThreadLocal of the saving thread, so elsewhere the mask came back as a
 * [-1] array.</li>
 * </ul>
 */
@Tag(TagNames.SAMEDIFF)
@NativeTag
public class ClosedArrayEqualityTest extends BaseNd4jTestWithBackends {

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void closedArrayEqualsItself(Nd4jBackend backend) {
        INDArray open = Nd4j.create(DataType.FLOAT, 3);
        INDArray closed = Nd4j.create(DataType.FLOAT, 3);
        closed.close();
        assertTrue(closed.wasClosed(), "the array is closed");

        assertTrue(closed.equals(closed), "a closed array equals itself");

        List<INDArray> arrays = new ArrayList<>();
        arrays.add(closed);
        arrays.add(open);
        assertTrue(arrays.contains(closed), "the list holds the closed instance");
        assertEquals(0, arrays.indexOf(closed), "index of the closed instance");
        assertTrue(arrays.remove(closed), "removing the closed instance");
        assertEquals(1, arrays.size(), "arrays left");
        assertFalse(arrays.contains(closed), "the closed instance is gone");
        open.close();
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void multiDataSetNullMaskLoadedOnAnotherThread(Nd4jBackend backend) throws Exception {
        INDArray features0 = Nd4j.createFromArray(new float[][]{{1, 2, 3}, {4, 5, 6}});
        INDArray features1 = Nd4j.createFromArray(new float[][]{{7, 8, 9}, {10, 11, 12}});
        INDArray labels = Nd4j.createFromArray(new float[][]{{13, 14}, {15, 16}});
        INDArray realMask = Nd4j.ones(DataType.FLOAT, 2, 3);
        MultiDataSet saved = new MultiDataSet(new INDArray[]{features0, features1}, new INDArray[]{labels},
                new INDArray[]{null, realMask}, null);
        ByteArrayOutputStream bytes = new ByteArrayOutputStream();
        saved.save(bytes);
        byte[] serialized = bytes.toByteArray();

        AtomicReference<MultiDataSet> loaded = new AtomicReference<>();
        AtomicReference<Throwable> failure = new AtomicReference<>();
        Thread loader = new Thread(() -> {
            try {
                MultiDataSet m = new MultiDataSet();
                m.load(new ByteArrayInputStream(serialized));
                loaded.set(m);
            } catch (IOException | RuntimeException e) {
                failure.set(e);
            }
        });
        loader.start();
        loader.join();
        if (failure.get() != null) {
            throw new AssertionError("loading on another thread failed", failure.get());
        }

        INDArray[] masks = loaded.get().getFeaturesMaskArrays();
        assertNotNull(masks, "feature masks");
        assertEquals(2, masks.length, "feature mask count");
        assertNull(masks[0], "the null mask loads as null");
        assertEquals(realMask, masks[1], "the real mask");
    }
}
