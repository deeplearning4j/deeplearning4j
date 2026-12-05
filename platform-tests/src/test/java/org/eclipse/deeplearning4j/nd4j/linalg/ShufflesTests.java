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

package org.eclipse.deeplearning4j.nd4j.linalg;

import lombok.val;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.MethodSource;

import org.nd4j.common.tests.tags.NativeTag;
import org.nd4j.common.tests.tags.TagNames;
import org.nd4j.linalg.BaseNd4jTestWithBackends;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.executioner.OpExecutioner;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.factory.Nd4jBackend;
import org.nd4j.linalg.indexing.NDArrayIndex;
import org.nd4j.common.util.ArrayUtil;
import org.nd4j.nativeblas.NativeOps;
import org.nd4j.nativeblas.NativeOpsHolder;
import org.nd4j.nativeblas.OpaqueNDArray;
import org.nd4j.nativeblas.OpaqueNDArrayArr;

import java.lang.ref.Reference;
import java.util.*;


import static org.junit.jupiter.api.Assertions.*;

@NativeTag
@Tag(TagNames.RNG)
public class ShufflesTests extends BaseNd4jTestWithBackends {

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testSimpleShuffle1(Nd4jBackend backend) {
        INDArray array = Nd4j.zeros(10, 10);
        for (int x = 0; x < 10; x++) {
            array.getRow(x).assign(x);
        }

//        System.out.println(array);

        OrderScanner2D scanner = new OrderScanner2D(array);

        assertArrayEquals(new float[] {0f, 1f, 2f, 3f, 4f, 5f, 6f, 7f, 8f, 9f}, scanner.getMap(), 0.01f);

        Nd4j.shuffle(array, 1);

//        System.out.println(array);

        ArrayUtil.argMin(new int[] {});

        assertTrue(scanner.compareRow(array));
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testSimpleShuffle2(Nd4jBackend backend) {
        INDArray array = Nd4j.zeros(10, 10);
        for (int x = 0; x < 10; x++) {
            array.getColumn(x).assign(x);
        }
//        System.out.println(array);

        OrderScanner2D scanner = new OrderScanner2D(array);
        assertArrayEquals(new float[] {0f, 0f, 0f, 0f, 0f, 0f, 0f, 0f, 0f, 0f}, scanner.getMap(), 0.01f);
        Nd4j.shuffle(array, 0);
//        System.out.println(array);
        assertTrue(scanner.compareColumn(array));
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testSimpleShuffle3(Nd4jBackend backend) {
        INDArray array = Nd4j.zeros(11, 10);
        for (int x = 0; x < 11; x++) {
            array.getRow(x).assign(x);
        }

//        System.out.println(array);
        OrderScanner2D scanner = new OrderScanner2D(array);

        assertArrayEquals(new float[] {0f, 1f, 2f, 3f, 4f, 5f, 6f, 7f, 8f, 9f, 10f}, scanner.getMap(), 0.01f);
        Nd4j.shuffle(array, 1);
//        System.out.println(array);
        assertTrue(scanner.compareRow(array));
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testShuffleActualMemoryOnHostSide(Nd4jBackend backend){
        String backendName = backend.getClass().getName().toLowerCase();
        if (backendName.contains("jcublasbackend")) {
            INDArray array = Nd4j.linspace(1, 3*10, 3*10).reshape(10, 3);
            for (int i = 0; i < 10; i++) {
                //change each row to {i+1.0, i+1.0, i+1.0} with putScalar
                array.putScalar(i, 0, i + 1.0);
                array.putScalar(i, 1, i + 1.0);
                array.putScalar(i, 2, i + 1.0);
            }
            //after putScalar calls we have modified buffer only on the Cpu side

            OrderScanner2D scanner = new OrderScanner2D(array);

            assertArrayEquals(new float[] { 1f, 2f, 3f, 4f, 5f, 6f, 7f, 8f, 9f, 10f}, scanner.getMap(), 0.01f);
            Nd4j.shuffle(array, 1);

            assertTrue(scanner.compareRow(array));
        }
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testSymmetricShuffle1(Nd4jBackend backend) {
        INDArray features = Nd4j.zeros(10, 10);
        INDArray labels = Nd4j.zeros(10, 3);
        for (int x = 0; x < 10; x++) {
            features.getRow(x).assign(x);
            labels.getRow(x).assign(x);
        }
//        System.out.println(features);

        OrderScanner2D scanner = new OrderScanner2D(features);

        assertArrayEquals(new float[] {0f, 1f, 2f, 3f, 4f, 5f, 6f, 7f, 8f, 9f}, scanner.getMap(), 0.01f);

        List<INDArray> list = new ArrayList<>();
        list.add(features);
        list.add(labels);

        Nd4j.shuffle(list, 1);

        ArrayUtil.argMin(new int[] {});

        assertTrue(scanner.compareRow(features));

        for (int x = 0; x < 10; x++) {
            double val = features.getRow(x).getDouble(0);
            INDArray row = labels.getRow(x);

            for (int y = 0; y < row.length(); y++) {
                assertEquals(val, row.getDouble(y), 0.001);
            }
        }
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testSymmetricShuffle2(Nd4jBackend backend) {
        INDArray features = Nd4j.zeros(10, 10, 20);
        INDArray labels = Nd4j.zeros(10, 10, 3);

        for (int x = 0; x < 10; x++) {
            features.slice(x).assign(x);
            labels.slice(x).assign(x);
        }

//        System.out.println(features);

        OrderScanner3D scannerFeatures = new OrderScanner3D(features);
        OrderScanner3D scannerLabels = new OrderScanner3D(labels);

        List<INDArray> list = new ArrayList<>();
        list.add(features);
        list.add(labels);

        Nd4j.shuffle(list, 1, 2);

//        System.out.println(features);
//        System.out.println("------------------");
//        System.out.println(labels);

        assertTrue(scannerFeatures.compareSlice(features));
        assertTrue(scannerLabels.compareSlice(labels));

        for (int x = 0; x < 10; x++) {
            double val = features.slice(x).getDouble(0);
            INDArray row = labels.slice(x);

            for (int y = 0; y < row.length(); y++) {
                assertEquals(val, row.getDouble(y), 0.001);
            }
        }
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testSymmetricShuffle3(Nd4jBackend backend) {
        INDArray features = Nd4j.zeros(10, 10, 20);
        INDArray featuresMask = Nd4j.zeros(10, 20);
        INDArray labels = Nd4j.zeros(10, 10, 3);
        INDArray labelsMask = Nd4j.zeros(10, 3);

        for (int x = 0; x < 10; x++) {
            features.slice(x).assign(x);
            featuresMask.slice(x).assign(x);
            labels.slice(x).assign(x);
            labelsMask.slice(x).assign(x);
        }

        OrderScanner3D scannerFeatures = new OrderScanner3D(features);
        OrderScanner3D scannerLabels = new OrderScanner3D(labels);
        OrderScanner3D scannerFeaturesMask = new OrderScanner3D(featuresMask);
        OrderScanner3D scannerLabelsMask = new OrderScanner3D(labelsMask);


        List<INDArray> arrays = new ArrayList<>();
        arrays.add(features);
        arrays.add(labels);
        arrays.add(featuresMask);
        arrays.add(labelsMask);

        List<long[]> dimensions = new ArrayList<>();
        dimensions.add(ArrayUtil.range(1, (long) features.rank()));
        dimensions.add(ArrayUtil.range(1,(long) labels.rank()));
        dimensions.add(ArrayUtil.range(1, (long)featuresMask.rank()));
        dimensions.add(ArrayUtil.range(1, (long) labelsMask.rank()));

        Nd4j.shuffle(arrays, new Random(11), dimensions);

        assertTrue(scannerFeatures.compareSlice(features));
        assertTrue(scannerLabels.compareSlice(labels));
        assertTrue(scannerFeaturesMask.compareSlice(featuresMask));
        assertTrue(scannerLabelsMask.compareSlice(labelsMask));


        for (int x = 0; x < 10; x++) {
            double val = features.slice(x).getDouble(0);
            INDArray sliceLabels = labels.slice(x);
            INDArray sliceLabelsMask = labelsMask.slice(x);
            INDArray sliceFeaturesMask = featuresMask.slice(x);

            for (int y = 0; y < sliceLabels.length(); y++) {
                assertEquals(val, sliceLabels.getDouble(y), 0.001);
            }

            for (int y = 0; y < sliceLabelsMask.length(); y++) {
                assertEquals(val, sliceLabelsMask.getDouble(y), 0.001);
            }

            for (int y = 0; y < sliceFeaturesMask.length(); y++) {
                assertEquals(val, sliceFeaturesMask.getDouble(y), 0.001);
            }
        }
    }


    /**
     * There's SMALL chance this test will randomly fail, since spread isn't too big
     * @throws Exception
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testHalfVectors1(Nd4jBackend backend) {
        int[] array1 = ArrayUtil.buildHalfVector(new Random(12), 20);
        int[] array2 = ArrayUtil.buildHalfVector(new Random(75), 20);

        assertFalse(Arrays.equals(array1, array2));

        assertEquals(20, array1.length);
        assertEquals(20, array2.length);

        for (int i = 0; i < array1.length; i++) {
            if (i >= array1.length / 2) {
                assertEquals(-1, array1[i],"Failed on element [" + i + "]");
                assertEquals(-1, array2[i],"Failed on element [" + i + "]");
            } else {
                assertNotEquals(-1, array1[i],"Failed on element [" + i + "]");
                assertNotEquals(-1, array2[i],"Failed on element [" + i + "]");
            }
        }
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testInterleavedVector1(Nd4jBackend backend) {
        int[] array1 = ArrayUtil.buildInterleavedVector(new Random(12), 20);
        int[] array2 = ArrayUtil.buildInterleavedVector(new Random(75), 20);

        assertFalse(Arrays.equals(array1, array2));

        assertEquals(20, array1.length);
        assertEquals(20, array2.length);

        for (int i = 0; i < array1.length; i++) {
            if (i % 2 != 0) {
                assertEquals( -1, array1[i],"Failed on element [" + i + "]");
                assertEquals(-1, array2[i],"Failed on element [" + i + "]");
            } else {
                assertNotEquals(-1, array1[i],"Failed on element [" + i + "]");
                assertNotEquals( -1, array2[i],"Failed on element [" + i + "]");
            }
        }
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testInterleavedVector3(Nd4jBackend backend) {
        for (int e = 0; e < 1000; e++) {
            int length = e + 256; //RandomUtils.nextInt(121, 2073);
            int[] array1 = ArrayUtil.buildInterleavedVector(new Random(System.currentTimeMillis()), length);
            val set = new HashSet<Integer>();

            for (int i = 0; i < length; i++) {
                val v = array1[i];

                // skipping passive swap step
                if (v < 0)
                    continue;

                // checking that each swap pair is unique
                if (set.contains(Integer.valueOf(v)))
                    throw new IllegalStateException("Duplicate found");

                set.add(Integer.valueOf(v));

                // checking that each swap pair is unidirectional
                assertEquals(-1, array1[v]);
            }

            // set should have half of length defined
            assertTrue(set.size() >= length / 2 - 1);
        }
    }

    /**
     * Shuffle contract: for r in map order, when map[r] >= 0, item r is swapped with item map[r]. The
     * backends must produce exactly the result of those ordered swaps (the CPU reference), for the map
     * the factory derives from the same seeded Random.
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testShuffleMatchesOrderedSwapReference(Nd4jBackend backend) {
        for (char order : new char[] {'c', 'f'}) {
            for (int items : new int[] {2, 9, 64, 1001}) {
                final int seed = 31 * items + order;
                final int width = 5;
                double[][] rows = new double[items][width];
                for (int item = 0; item < items; item++) {
                    for (int e = 0; e < width; e++) {
                        rows[item][e] = item * 100.0 + e;
                    }
                }
                double[] vector = new double[items];
                for (int item = 0; item < items; item++) {
                    vector[item] = 7.0 * item - 3.0;
                }

                INDArray matrix = Nd4j.create(rows).dup(order);
                INDArray labels = Nd4j.create(rows).mul(-1).dup(order);
                Nd4j.shuffle(Arrays.asList(matrix, labels), new Random(seed),
                        Collections.singletonList(new long[] {1}));
                int[] map = ArrayUtil.buildInterleavedVector(new Random(seed), items);
                double[][] expectedRows = applyOrderedSwaps(rows, map);
                for (int item = 0; item < items; item++) {
                    assertArrayEquals(expectedRows[item], matrix.getRow(item).toDoubleVector(), 0.0,
                            "order " + order + ", " + items + " items, features row " + item);
                    for (int e = 0; e < width; e++) {
                        assertEquals(-expectedRows[item][e], labels.getDouble(item, e), 0.0,
                                "order " + order + ", " + items + " items, labels row " + item);
                    }
                }

                INDArray vectorArray = Nd4j.createFromArray(vector);
                Nd4j.shuffle(vectorArray, new Random(seed), 0);
                double[][] vectorRows = new double[items][1];
                for (int item = 0; item < items; item++) {
                    vectorRows[item][0] = vector[item];
                }
                double[][] expectedVector = applyOrderedSwaps(vectorRows, map);
                for (int item = 0; item < items; item++) {
                    assertEquals(expectedVector[item][0], vectorArray.getDouble(item), 0.0,
                            "order " + order + ", " + items + " items, vector element " + item);
                }
            }
        }
    }

    /**
     * random_shuffle on a vector must return a permutation of its input, including a strided vector view
     * (a matrix column), and must not collapse the data onto one element.
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testRandomShuffleVectorIsPermutation(Nd4jBackend backend) {
        for (int length : new int[] {3, 257, 5000}) {
            INDArray contiguous = Nd4j.linspace(1, length, length, org.nd4j.linalg.api.buffer.DataType.DOUBLE);
            INDArray matrix = Nd4j.linspace(1, 3L * length, 3L * length, org.nd4j.linalg.api.buffer.DataType.DOUBLE)
                    .reshape('c', length, 3);
            INDArray column = matrix.getColumn(1);
            double[] columnBefore = column.toDoubleVector();

            for (INDArray input : new INDArray[] {contiguous, column}) {
                double[] before = input.toDoubleVector();
                INDArray[] result = Nd4j.exec(new org.nd4j.linalg.api.ops.random.custom.RandomShuffle(input, 7, 11));
                double[] after = result[0].toDoubleVector();
                double[] sortedBefore = before.clone();
                double[] sortedAfter = after.clone();
                Arrays.sort(sortedBefore);
                Arrays.sort(sortedAfter);
                assertArrayEquals(sortedBefore, sortedAfter, 0.0,
                        "random_shuffle length " + length + " must permute its input");
            }
            // The column view was shuffled through its own stride; the other matrix columns are untouched
            // or the column itself was permuted in place, but its multiset is preserved either way.
            double[] columnAfter = column.toDoubleVector();
            double[] a = columnBefore.clone();
            double[] b = columnAfter.clone();
            Arrays.sort(a);
            Arrays.sort(b);
            assertArrayEquals(a, b, 0.0, "random_shuffle length " + length + " corrupted the column view");
            for (int row = 0; row < length; row++) {
                assertEquals(row * 3.0 + 1.0, matrix.getDouble(row, 0), 0.0, "column 0 row " + row);
                assertEquals(row * 3.0 + 3.0, matrix.getDouble(row, 2), 0.0, "column 2 row " + row);
            }
        }
    }

    /**
     * The raw NativeOps.shuffle entry point accepts ANY valid map, not only the disjoint pairs the factory
     * builds. Chained and overlapping maps (a slot swapped several times, swaps that share slots) must produce
     * exactly the ordered-swap result on every backend: features + labels in one call (rank 2, C and F order),
     * a rank-1 vector (elements are the slots) and a strided view whose TADs are not contiguous.
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testRawNativeShuffleOverlappingMapsMatchOrderedSwaps(Nd4jBackend backend) {
        final int rows = 7;
        final int width = 3;
        List<int[]> maps = new ArrayList<>();
        maps.add(new int[] {1, 2, 3, 4, 5, 6, 0});      // chained: each swap shares a slot with the previous
        maps.add(new int[] {3, 3, 3, -1, 0, 2, 6});     // overlapping: slot 3 is swapped three times
        maps.add(new int[] {6, -1, 0, 0, 6, 1, 3});     // overlapping targets in both directions
        maps.add(new int[] {0, 1, 2, 3, 4, 5, 6});      // self swaps only: identity
        Random random = new Random(42);
        for (int k = 0; k < 4; k++) {
            int[] map = new int[rows];
            for (int r = 0; r < rows; r++) {
                map[r] = random.nextInt(rows + 1) - 1;
            }
            maps.add(map);
        }

        for (int[] map : maps) {
            final String label = "map " + Arrays.toString(map);
            final int[] origin = orderedSwapOrigins(rows, map);
            for (char order : new char[] {'c', 'f'}) {
                INDArray features = Nd4j.create(DataType.FLOAT, new long[] {rows, width}, order);
                INDArray labels = Nd4j.create(DataType.FLOAT, new long[] {rows, width}, order);
                for (int r = 0; r < rows; r++) {
                    for (int e = 0; e < width; e++) {
                        features.putScalar(r, e, r * 10 + e);
                        labels.putScalar(r, e, -(r * 10 + e));
                    }
                }
                rawShuffle(new INDArray[] {features, labels}, new long[] {1}, map);
                for (int r = 0; r < rows; r++) {
                    for (int e = 0; e < width; e++) {
                        assertEquals(origin[r] * 10 + e, features.getFloat(r, e), 0.0f,
                                label + ", order " + order + ", features (" + r + ", " + e + ")");
                        assertEquals(-(origin[r] * 10 + e), labels.getFloat(r, e), 0.0f,
                                label + ", order " + order + ", labels (" + r + ", " + e + ")");
                    }
                }
            }

            float[] values = new float[rows];
            for (int r = 0; r < rows; r++) {
                values[r] = 5 * r + 1;
            }
            INDArray vector = Nd4j.createFromArray(values);
            rawShuffle(new INDArray[] {vector}, new long[] {0}, map);
            for (int r = 0; r < rows; r++) {
                assertEquals(5 * origin[r] + 1, vector.getFloat(r), 0.0f, label + ", vector element " + r);
            }

            // Even columns of a wider matrix: every TAD is a strided view; the odd columns must not move.
            INDArray parent = Nd4j.create(DataType.FLOAT, rows, 2L * width);
            for (int r = 0; r < rows; r++) {
                for (int c = 0; c < 2 * width; c++) {
                    parent.putScalar(r, c, r * 16 + c);
                }
            }
            INDArray view = parent.get(NDArrayIndex.all(), NDArrayIndex.interval(0L, 2L, 2L * width));
            rawShuffle(new INDArray[] {view}, new long[] {1}, map);
            for (int r = 0; r < rows; r++) {
                for (int c = 0; c < 2 * width; c++) {
                    float expected = c % 2 == 0 ? origin[r] * 16 + c : r * 16 + c;
                    assertEquals(expected, parent.getFloat(r, c), 0.0f,
                            label + ", strided view parent (" + r + ", " + c + ")");
                }
            }
        }
    }

    /**
     * A map naming a slot outside [0, slots), or shorter than the slot count, is rejected with the same
     * error on every backend, before any array is modified.
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testRawNativeShuffleRejectsOutOfRangeMap(Nd4jBackend backend) {
        final int rows = 5;
        final int width = 2;
        INDArray matrix = Nd4j.create(DataType.FLOAT, rows, width);
        for (int r = 0; r < rows; r++) {
            for (int e = 0; e < width; e++) {
                matrix.putScalar(r, e, r * 10 + e);
            }
        }
        float[][] before = matrix.toFloatMatrix();

        IllegalStateException outOfRange = assertThrows(IllegalStateException.class,
                () -> rawShuffle(new INDArray[] {matrix}, new long[] {1}, new int[] {1, 0, 5, -1, 2}));
        assertTrue(outOfRange.getMessage().contains("shuffle target 5 is outside the slot range 5"),
                outOfRange.getMessage());
        for (int r = 0; r < rows; r++) {
            assertArrayEquals(before[r], matrix.getRow(r).toFloatVector(), 0.0f, "rejected map modified row " + r);
        }

        IllegalStateException tooShort = assertThrows(IllegalStateException.class,
                () -> rawShuffle(new INDArray[] {matrix}, new long[] {1}, new int[] {1, 0}));
        assertTrue(tooShort.getMessage().contains("shuffle map is shorter than the number of shuffled slots"),
                tooShort.getMessage());
        for (int r = 0; r < rows; r++) {
            assertArrayEquals(before[r], matrix.getRow(r).toFloatVector(), 0.0f, "short map modified row " + r);
        }
    }

    /**
     * Many TADs: the device paths move every displaced slot in parallel (grid-stride over all moved TAD
     * elements, beyond one launch's worth of work), and the result must still equal the ordered swaps for
     * both the factory's interleaved map and a fully overlapping random map.
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testRawNativeShuffleLargeTadCountMatchesOrderedSwaps(Nd4jBackend backend) {
        final int rows = 300_000;
        final int width = 3;
        Random random = new Random(1234);
        int[] overlapping = new int[rows];
        for (int r = 0; r < rows; r++) {
            overlapping[r] = random.nextInt(rows);
        }
        List<int[]> maps = Arrays.asList(ArrayUtil.buildInterleavedVector(new Random(5), rows), overlapping);

        for (int m = 0; m < maps.size(); m++) {
            int[] map = maps.get(m);
            int[] origin = orderedSwapOrigins(rows, map);

            float[] values = new float[rows * width];
            for (int r = 0; r < rows; r++) {
                for (int e = 0; e < width; e++) {
                    values[r * width + e] = r * 4 + e;
                }
            }
            INDArray matrix = Nd4j.create(values, new long[] {rows, width}, DataType.FLOAT);
            rawShuffle(new INDArray[] {matrix}, new long[] {1}, map);
            float[][] actual = matrix.toFloatMatrix();
            for (int r = 0; r < rows; r++) {
                for (int e = 0; e < width; e++) {
                    if (actual[r][e] != origin[r] * 4 + e) {
                        fail("map " + m + ": row " + r + " element " + e + " expected " + (origin[r] * 4 + e)
                                + " but was " + actual[r][e]);
                    }
                }
            }

            float[] elements = new float[rows];
            for (int r = 0; r < rows; r++) {
                elements[r] = r;
            }
            INDArray vector = Nd4j.createFromArray(elements);
            rawShuffle(new INDArray[] {vector}, new long[] {0}, map);
            float[] shuffled = vector.toFloatVector();
            for (int r = 0; r < rows; r++) {
                if (shuffled[r] != origin[r]) {
                    fail("map " + m + ": vector element " + r + " expected " + origin[r] + " but was " + shuffled[r]);
                }
            }
        }
    }

    /**
     * The legacy two-array form of the raw NativeOps.shuffle entry point: x and z are distinct arrays and, for
     * r in order, row r of x is swapped with row map[r] of z, so BOTH arrays are written (CPU shuffleGeneric,
     * CUDA pack/unpackShuffleSlots, Vulkan legacy_shuffle with x and z outputs). z is freshly allocated -
     * zero-filled, and filled with distinct values so every moved z row is identifiable - and both arrays are
     * checked against the Java ordered-swap reference for chained, overlapping, identity and random maps,
     * for C and F order matrices, rank-1 vectors, and a batch of several (x, z) pairs in one call.
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testRawNativeShuffleSeparateXAndZMatchesTwoArraySwaps(Nd4jBackend backend) {
        final int rows = 7;
        final int width = 3;
        List<int[]> maps = new ArrayList<>();
        maps.add(new int[] {1, 2, 3, 4, 5, 6, 0});
        maps.add(new int[] {3, 3, 3, -1, 0, 2, 6});
        maps.add(new int[] {6, -1, 0, 0, 6, 1, 3});
        maps.add(new int[] {0, 1, 2, 3, 4, 5, 6});
        maps.add(new int[] {-1, -1, -1, -1, -1, -1, -1});
        Random random = new Random(77);
        for (int k = 0; k < 4; k++) {
            int[] map = new int[rows];
            for (int r = 0; r < rows; r++) {
                map[r] = random.nextInt(rows + 1) - 1;
            }
            maps.add(map);
        }

        for (int[] map : maps) {
            final int[] origin = twoArraySwapOrigins(rows, map);
            for (char order : new char[] {'c', 'f'}) {
                for (boolean zeroZ : new boolean[] {true, false}) {
                    final String label = "map " + Arrays.toString(map) + ", order " + order
                            + (zeroZ ? ", zero z" : ", valued z");
                    INDArray x = Nd4j.create(DataType.FLOAT, new long[] {rows, width}, order);
                    INDArray z = Nd4j.create(DataType.FLOAT, new long[] {rows, width}, order);
                    for (int r = 0; r < rows; r++) {
                        for (int e = 0; e < width; e++) {
                            x.putScalar(r, e, xValue(r, e));
                            if (!zeroZ) {
                                z.putScalar(r, e, zValue(r, e));
                            }
                        }
                    }
                    rawShuffle(new INDArray[] {x}, new INDArray[] {z}, new long[] {1}, map);
                    for (int r = 0; r < rows; r++) {
                        for (int e = 0; e < width; e++) {
                            assertEquals(twoArrayValue(origin[r], rows, e, zeroZ), x.getFloat(r, e), 0.0f,
                                    label + ", x (" + r + ", " + e + ")");
                            assertEquals(twoArrayValue(origin[rows + r], rows, e, zeroZ), z.getFloat(r, e), 0.0f,
                                    label + ", z (" + r + ", " + e + ")");
                        }
                    }
                }
            }

            float[] xValues = new float[rows];
            float[] zValues = new float[rows];
            for (int r = 0; r < rows; r++) {
                xValues[r] = xValue(r, 0);
                zValues[r] = zValue(r, 0);
            }
            INDArray xVector = Nd4j.createFromArray(xValues);
            INDArray zVector = Nd4j.createFromArray(zValues);
            rawShuffle(new INDArray[] {xVector}, new INDArray[] {zVector}, new long[] {0}, map);
            for (int r = 0; r < rows; r++) {
                assertEquals(twoArrayValue(origin[r], rows, 0, false), xVector.getFloat(r), 0.0f,
                        "map " + Arrays.toString(map) + ", x vector element " + r);
                assertEquals(twoArrayValue(origin[rows + r], rows, 0, false), zVector.getFloat(r), 0.0f,
                        "map " + Arrays.toString(map) + ", z vector element " + r);
            }
        }

        // Six (x, z) pairs in one call (18 legacy_shuffle inputs on Vulkan); far wider batches are covered by
        // testRawNativeShuffleManyArraysOnePassSamePermutation.
        final int pairs = 6;
        final int[] map = maps.get(1);
        final int[] origin = twoArraySwapOrigins(rows, map);
        INDArray[] xs = new INDArray[pairs];
        INDArray[] zs = new INDArray[pairs];
        for (int p = 0; p < pairs; p++) {
            xs[p] = Nd4j.create(DataType.FLOAT, rows, width);
            zs[p] = Nd4j.create(DataType.FLOAT, rows, width);
            for (int r = 0; r < rows; r++) {
                for (int e = 0; e < width; e++) {
                    xs[p].putScalar(r, e, xValue(r, e) + 1000 * p);
                    zs[p].putScalar(r, e, zValue(r, e) - 1000 * p);
                }
            }
        }
        rawShuffle(xs, zs, new long[] {1}, map);
        for (int p = 0; p < pairs; p++) {
            for (int r = 0; r < rows; r++) {
                for (int e = 0; e < width; e++) {
                    int xOrigin = origin[r];
                    int zOrigin = origin[rows + r];
                    float expectedX = xOrigin < rows ? xValue(xOrigin, e) + 1000 * p : zValue(xOrigin - rows, e) - 1000 * p;
                    float expectedZ = zOrigin < rows ? xValue(zOrigin, e) + 1000 * p : zValue(zOrigin - rows, e) - 1000 * p;
                    assertEquals(expectedX, xs[p].getFloat(r, e), 0.0f, "pair " + p + ", x (" + r + ", " + e + ")");
                    assertEquals(expectedZ, zs[p].getFloat(r, e), 0.0f, "pair " + p + ", z (" + r + ", " + e + ")");
                }
            }
        }
    }

    /**
     * One raw NativeOps.shuffle call over 40 arrays in place, and one over 24 distinct (x, z) pairs: far past the
     * 16 inputs a Vulkan recorded op used to be capped at (legacy_shuffle binds x, z and a move vector per array,
     * so 120 and 72 inputs here). Every array must receive the SAME row permutation - the ordered-swap reference
     * of the map - and keep its multiset of rows (each original row exactly once, every element intact). On
     * Vulkan each call must be ONE eager descriptor pass on the calling thread, not one pass per chunk of arrays.
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testRawNativeShuffleManyArraysOnePassSamePermutation(Nd4jBackend backend) {
        final int rows = 9;
        final int width = 3;
        final int[] map = ArrayUtil.buildInterleavedVector(new Random(4040), rows);

        // In place: x and z are the same 40 arrays, alternating C and F order.
        final int arrayCount = 40;
        final int[] origin = orderedSwapOrigins(rows, map);
        INDArray[] arrays = new INDArray[arrayCount];
        for (int a = 0; a < arrayCount; a++) {
            arrays[a] = Nd4j.create(DataType.FLOAT, new long[] {rows, width}, a % 2 == 0 ? 'c' : 'f');
            for (int r = 0; r < rows; r++) {
                for (int e = 0; e < width; e++) {
                    arrays[a].putScalar(r, e, taggedValue(a, r, e));
                }
            }
        }
        long passesBefore = callingThreadEagerPasses();
        rawShuffle(arrays, new long[] {1}, map);
        assertSingleEagerPass(passesBefore, "in-place shuffle of " + arrayCount + " arrays");
        for (int a = 0; a < arrayCount; a++) {
            int[] observed = new int[rows];
            for (int r = 0; r < rows; r++) {
                observed[r] = taggedSlotOrigin(arrays[a], r, a, rows, width, "array " + a);
            }
            assertIsPermutation(observed, rows, "array " + a + " rows");
            assertArrayEquals(origin, observed, "array " + a + " row permutation (map " + Arrays.toString(map) + ")");
        }

        // Two-array form: 24 distinct (x, z) pairs, every one swapped by the same map.
        final int pairs = 24;
        final int[] twoArrayOrigin = twoArraySwapOrigins(rows, map);
        INDArray[] xs = new INDArray[pairs];
        INDArray[] zs = new INDArray[pairs];
        for (int p = 0; p < pairs; p++) {
            xs[p] = Nd4j.create(DataType.FLOAT, rows, width);
            zs[p] = Nd4j.create(DataType.FLOAT, rows, width);
            for (int r = 0; r < rows; r++) {
                for (int e = 0; e < width; e++) {
                    xs[p].putScalar(r, e, taggedValue(p, r, e));
                    zs[p].putScalar(r, e, -taggedValue(p, r, e));
                }
            }
        }
        passesBefore = callingThreadEagerPasses();
        rawShuffle(xs, zs, new long[] {1}, map);
        assertSingleEagerPass(passesBefore, "two-array shuffle of " + pairs + " pairs");
        for (int p = 0; p < pairs; p++) {
            int[] observed = new int[2 * rows];
            for (int r = 0; r < rows; r++) {
                observed[r] = taggedSlotOrigin(xs[p], r, p, rows, width, "pair " + p + " x");
                observed[rows + r] = taggedSlotOrigin(zs[p], r, p, rows, width, "pair " + p + " z");
            }
            assertIsPermutation(observed, 2 * rows, "pair " + p + " slots");
            assertArrayEquals(twoArrayOrigin, observed,
                    "pair " + p + " slot permutation (map " + Arrays.toString(map) + ")");
        }
    }

    /**
     * The factory path, Nd4j.shuffle over a collection, with 24 arrays sharing one dimension: the backend issues
     * one raw shuffle over all of them with one random map. Every array must end with the same row permutation
     * and keep its multiset of rows; on Vulkan the whole shuffle is one eager descriptor pass.
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testCollectionShuffleManyArraysSamePermutation(Nd4jBackend backend) {
        final int rows = 11;
        final int width = 2;
        final int arrayCount = 24;
        List<INDArray> arrays = new ArrayList<>();
        for (int a = 0; a < arrayCount; a++) {
            INDArray array = Nd4j.create(DataType.FLOAT, rows, width);
            for (int r = 0; r < rows; r++) {
                for (int e = 0; e < width; e++) {
                    array.putScalar(r, e, taggedValue(a, r, e));
                }
            }
            arrays.add(array);
        }
        long passesBefore = callingThreadEagerPasses();
        Nd4j.shuffle(arrays, new Random(2424), 1);
        assertSingleEagerPass(passesBefore, "collection shuffle of " + arrayCount + " arrays");
        int[] reference = null;
        for (int a = 0; a < arrayCount; a++) {
            int[] observed = new int[rows];
            for (int r = 0; r < rows; r++) {
                observed[r] = taggedSlotOrigin(arrays.get(a), r, a, rows, width, "array " + a);
            }
            assertIsPermutation(observed, rows, "array " + a + " rows");
            if (reference == null) {
                reference = observed;
            } else {
                assertArrayEquals(reference, observed, "array " + a + " permutation differs from array 0");
            }
        }
    }

    /** A distinct positive value for every (array, row, element): rows and elements stay identifiable after a move. */
    private static float taggedValue(int array, int row, int element) {
        return array * 1000 + row * 10 + element + 1;
    }

    /**
     * The origin slot id now held by row {@code row} of {@code array}, filled with {@link #taggedValue} (an x row,
     * id = original row) or its negation (a z row, id = rows + original row); asserts every element of the row
     * came from that same original row of this array, so no row was torn or taken from another array.
     */
    private static int taggedSlotOrigin(INDArray array, int row, int arrayIndex, int rows, int width, String label) {
        float first = array.getFloat(row, 0);
        boolean fromZ = first < 0;
        int originRow = Math.round((Math.abs(first) - 1 - 1000f * arrayIndex) / 10f);
        assertTrue(originRow >= 0 && originRow < rows,
                label + " row " + row + " holds " + first + ", which is no row of this array");
        for (int e = 0; e < width; e++) {
            float expected = fromZ ? -taggedValue(arrayIndex, originRow, e) : taggedValue(arrayIndex, originRow, e);
            assertEquals(expected, array.getFloat(row, e), 0.0f, label + " (" + row + ", " + e + ")");
        }
        return fromZ ? rows + originRow : originRow;
    }

    /** Asserts {@code ids} holds every id in [0, n) exactly once: the multiset of rows is preserved. */
    private static void assertIsPermutation(int[] ids, int n, String label) {
        assertEquals(n, ids.length, label + " count");
        boolean[] seen = new boolean[n];
        for (int id : ids) {
            assertTrue(id >= 0 && id < n, label + ": id " + id + " out of range");
            assertFalse(seen[id], label + ": row " + id + " appears twice " + Arrays.toString(ids));
            seen[id] = true;
        }
    }

    private static boolean isVulkanBackend() {
        return Nd4j.getExecutioner().type() == OpExecutioner.ExecutionerType.VULKAN;
    }

    /** Eager descriptor passes this thread has run on Vulkan; -1 on every other backend. */
    private static long callingThreadEagerPasses() {
        if (!isVulkanBackend()) {
            return -1;
        }
        long passes = NativeOpsHolder.getInstance().getVulkanNativeOps().vulkanGetEagerReplayCount();
        assertTrue(passes >= 0, "Vulkan eager pass counter must be readable, got " + passes);
        return passes;
    }

    /** On Vulkan, asserts exactly one eager descriptor pass ran since {@code before}. */
    private static void assertSingleEagerPass(long before, String label) {
        if (!isVulkanBackend()) {
            return;
        }
        assertEquals(before + 1, callingThreadEagerPasses(), label + " must run as ONE Vulkan eager pass");
    }

    private static float xValue(int row, int element) {
        return row * 10 + element + 1;
    }

    private static float zValue(int row, int element) {
        return -(row * 10 + element + 1);
    }

    /** The original value now held by a slot whose two-array origin id is {@code id} (x ids first, then z). */
    private static float twoArrayValue(int id, int rows, int element, boolean zeroZ) {
        if (id < rows) {
            return xValue(id, element);
        }
        return zeroZ ? 0.0f : zValue(id - rows, element);
    }

    /**
     * Two-array ordered swaps over ids [x rows..., z rows...]: for r in order, when map[r] >= 0, x row r is
     * swapped with z row map[r]. origin[id] = the id whose original contents end in that slot.
     */
    private static int[] twoArraySwapOrigins(int rows, int[] map) {
        int[] origin = new int[2 * rows];
        for (int s = 0; s < 2 * rows; s++) {
            origin[s] = s;
        }
        for (int r = 0; r < rows; r++) {
            int target = map[r];
            if (target < 0) {
                continue;
            }
            int held = origin[r];
            origin[r] = origin[rows + target];
            origin[rows + target] = held;
        }
        return origin;
    }

    /**
     * Calls the raw NativeOps.shuffle entry point with distinct x and z arrays (the legacy two-array swap)
     * and surfaces the native error as an IllegalStateException.
     */
    private static void rawShuffle(INDArray[] xs, INDArray[] zs, long[] dimensions, int[] map) {
        assertEquals(xs.length, zs.length, "x and z array counts");
        NativeOps nativeOps = Nd4j.getNativeOps();
        INDArray dimensionArray = Nd4j.createFromArray(dimensions);
        INDArray mapArray = Nd4j.createFromArray(map);
        try (OpaqueNDArrayArr xPointers = OpaqueNDArrayArr.createFrom(xs);
             OpaqueNDArrayArr zPointers = OpaqueNDArrayArr.createFrom(zs);
             OpaqueNDArray dimensionOpaque = OpaqueNDArray.fromINDArrayUncached(dimensionArray);
             OpaqueNDArray mapOpaque = OpaqueNDArray.fromINDArrayUncached(mapArray)) {
            nativeOps.clearLastError();
            nativeOps.shuffle(null, xPointers, zPointers, xs.length, dimensionOpaque, mapOpaque);
            if (nativeOps.lastErrorCode() != 0) {
                String message = nativeOps.lastErrorMessage();
                nativeOps.clearLastError();
                throw new IllegalStateException(message);
            }
        } finally {
            Reference.reachabilityFence(xs);
            Reference.reachabilityFence(zs);
            Reference.reachabilityFence(dimensionArray);
            Reference.reachabilityFence(mapArray);
        }
    }

    /**
     * Calls the raw NativeOps.shuffle entry point in place (x and z are the same arrays), as the backend
     * factories do, and surfaces the native error as an IllegalStateException.
     */
    private static void rawShuffle(INDArray[] arrays, long[] dimensions, int[] map) {
        NativeOps nativeOps = Nd4j.getNativeOps();
        INDArray dimensionArray = Nd4j.createFromArray(dimensions);
        INDArray mapArray = Nd4j.createFromArray(map);
        try (OpaqueNDArrayArr pointers = OpaqueNDArrayArr.createFrom(arrays);
             OpaqueNDArray dimensionOpaque = OpaqueNDArray.fromINDArrayUncached(dimensionArray);
             OpaqueNDArray mapOpaque = OpaqueNDArray.fromINDArrayUncached(mapArray)) {
            nativeOps.clearLastError();
            nativeOps.shuffle(null, pointers, pointers, arrays.length, dimensionOpaque, mapOpaque);
            if (nativeOps.lastErrorCode() != 0) {
                String message = nativeOps.lastErrorMessage();
                nativeOps.clearLastError();
                throw new IllegalStateException(message);
            }
        } finally {
            Reference.reachabilityFence(arrays);
            Reference.reachabilityFence(dimensionArray);
            Reference.reachabilityFence(mapArray);
        }
    }

    /** origin[s] = the slot whose original contents end in slot s after the ordered swaps of {@code map}. */
    private static int[] orderedSwapOrigins(int slots, int[] map) {
        int[] origin = new int[slots];
        for (int s = 0; s < slots; s++) {
            origin[s] = s;
        }
        for (int r = 0; r < slots; r++) {
            int target = map[r];
            if (target < 0) {
                continue;
            }
            int held = origin[r];
            origin[r] = origin[target];
            origin[target] = held;
        }
        return origin;
    }

    private static double[][] applyOrderedSwaps(double[][] rows, int[] map) {
        double[][] result = new double[rows.length][];
        for (int i = 0; i < rows.length; i++) {
            result[i] = rows[i].clone();
        }
        for (int r = 0; r < rows.length; r++) {
            int target = map[r];
            if (target < 0) {
                continue;
            }
            double[] held = result[r];
            result[r] = result[target];
            result[target] = held;
        }
        return result;
    }


    public static class OrderScanner3D {
        private float[] map;

        public OrderScanner3D(INDArray data) {
            map = measureState(data);
        }

        public float[] measureState(INDArray data) {
            // for 3D we save 0 element for each slice.
            float[] result = new float[(int) data.shape()[0]];

            for (int x = 0; x < data.shape()[0]; x++) {
                result[x] = data.slice(x).getFloat(0);
            }

            return result;
        }

        public boolean compareSlice(INDArray data) {
            float[] newMap = measureState(data);

            if (newMap.length != map.length) {
                System.out.println("Different map lengths");
                return false;
            }

            if (Arrays.equals(map, newMap)) {
//                System.out.println("Maps are equal");
                return false;
            }

            for (int x = 0; x < data.shape()[0]; x++) {
                INDArray slice = data.slice(x);

                for (int y = 0; y < slice.length(); y++) {
                    if (Math.abs(slice.getFloat(y) - newMap[x]) > Nd4j.EPS_THRESHOLD) {
                        System.out.print("Different data in a row");
                        return false;
                    }
                }
            }


            return true;
        }
    }


    public static class OrderScanner2D {
        private float[] map;

        public OrderScanner2D(INDArray data) {
            map = measureState(data);
        }

        public float[] measureState(INDArray data) {
            float[] result = new float[data.rows()];

            for (int x = 0; x < data.rows(); x++) {
                result[x] = data.getRow(x).getFloat(0);
            }

            return result;
        }

        public boolean compareRow(INDArray newData) {
            float[] newMap = measureState(newData);

            if (newMap.length != map.length) {
                System.out.println("Different map lengths");
                return false;
            }

            if (Arrays.equals(map, newMap)) {
//                System.out.println("Maps are equal");
                return false;
            }

            for (int x = 0; x < newData.rows(); x++) {
                INDArray row = newData.getRow(x);
                for (int y = 0; y < row.length(); y++) {
                    if (Math.abs(row.getFloat(y) - newMap[x]) > Nd4j.EPS_THRESHOLD) {
                        System.out.print("Different data in a row");
                        return false;
                    }
                }
            }

            return true;
        }

        public boolean compareColumn(INDArray newData) {
            float[] newMap = measureState(newData);

            if (newMap.length != map.length) {
                System.out.println("Different map lengths");
                return false;
            }

            if (Arrays.equals(map, newMap)) {
//                System.out.println("Maps are equal");
                return false;
            }

            for (int x = 0; x < newData.rows(); x++) {
                INDArray column = newData.getColumn(x);
                double val = column.getDouble(0);
                for (int y = 0; y < column.length(); y++) {
                    if (Math.abs(column.getFloat(y) - val) > Nd4j.EPS_THRESHOLD) {
                        System.out.print("Different data in a column: " + column.getFloat(y));
                        return false;
                    }
                }
            }

            return true;
        }

        public float[] getMap() {
            return map;
        }
    }

    @Override
    public char ordering() {
        return 'c';
    }
}
