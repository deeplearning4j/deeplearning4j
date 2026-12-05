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
package org.eclipse.deeplearning4j.nd4j.linalg.primitives;

import org.junit.jupiter.api.Tag;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.common.primitives.Counter;
import org.nd4j.common.primitives.CounterMap;
import org.nd4j.common.primitives.Pair;
import org.nd4j.common.tests.tags.NativeTag;
import org.nd4j.common.tests.tags.TagNames;
import org.nd4j.linalg.BaseNd4jTestWithBackends;
import org.nd4j.linalg.factory.Nd4jBackend;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertNull;

/**
 * {@link Counter#argMax()} and {@link CounterMap#argMax()} with a NaN count (INC-513fe7ccf87b).
 *
 * <p>A NaN count carries no order: it can neither win nor, as the FIRST entry, make every later count lose
 * ({@code count > NaN} is false). The answer used to depend on the iteration order of the backing
 * {@code ConcurrentHashMap}: the same counts gave a different key when the NaN iterated first. Counter and CounterMap
 * are host count keepers, not index reductions, so the rule here is the best finite count: NaN counts are skipped, an
 * all-NaN counter answers its first key, ties keep the first key, an empty counter answers null.</p>
 *
 * <p>The backing maps are hash-ordered, so every row that depends on a NaN iterating FIRST states that as a
 * PRECONDITION (it fails the row, never passes it): small non-negative Integer keys iterate in ascending key order in a
 * default-sized table, and the row asserts it before relying on it.</p>
 */
@NativeTag
@Tag(TagNames.CUSTOM_FUNCTIONALITY)
public class CounterArgMaxNaNTest extends BaseNd4jTestWithBackends {

    private static Counter<Integer> counterOf(double... counts) {
        Counter<Integer> counter = new Counter<>();
        for (int key = 0; key < counts.length; key++) counter.setCount(key, counts[key]);
        return counter;
    }

    private static void requireIteratesFirst(Counter<Integer> counter, int key) {
        assertEquals(key, counter.keySet().iterator().next(),
                "PRECONDITION: key " + key + " must iterate first, or this row does not test the defect");
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void nanFirstEntryDoesNotStick(Nd4jBackend backend) {
        Counter<Integer> counter = counterOf(Double.NaN, 2.0, 5.0, 1.0);
        requireIteratesFirst(counter, 0);
        assertEquals(2, counter.argMax(), "the NaN count of the first entry must not win");
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void nanLaterEntryIsSkipped(Nd4jBackend backend) {
        Counter<Integer> counter = counterOf(1.0, Double.NaN, 5.0, 2.0);
        assertEquals(2, counter.argMax(), "a NaN count in a later entry is skipped");
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void allNaNAnswersTheFirstKey(Nd4jBackend backend) {
        Counter<Integer> counter = counterOf(Double.NaN, Double.NaN, Double.NaN);
        requireIteratesFirst(counter, 0);
        assertEquals(0, counter.argMax(), "an all-NaN counter answers its first key, never null");
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void tieKeepsTheFirstKeyAndAnEmptyCounterAnswersNull(Nd4jBackend backend) {
        Counter<Integer> tie = counterOf(3.0, 3.0, 1.0);
        requireIteratesFirst(tie, 0);
        assertEquals(0, tie.argMax(), "a tie keeps the first key");
        assertNull(new Counter<Integer>().argMax(), "an empty counter has no maximum");
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void counterMapNanFirstCounterDoesNotStick(Nd4jBackend backend) {
        CounterMap<Integer, Integer> map = new CounterMap<>();
        map.setCount(0, 0, Double.NaN);
        map.setCount(1, 0, 4.0);
        assertEquals(0, map.keySet().iterator().next(),
                "PRECONDITION: counter 0 must iterate first, or this row does not test the defect");
        Pair<Integer, Integer> best = map.argMax();
        assertNotNull(best);
        assertEquals(1, best.getFirst(), "the counter whose best count is NaN must not win");
        assertEquals(0, best.getSecond());
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void counterMapAllNaNAnswersTheFirstPair(Nd4jBackend backend) {
        CounterMap<Integer, Integer> map = new CounterMap<>();
        map.setCount(0, 0, Double.NaN);
        map.setCount(1, 0, Double.NaN);
        assertEquals(0, map.keySet().iterator().next(),
                "PRECONDITION: counter 0 must iterate first, or this row does not test the defect");
        Pair<Integer, Integer> best = map.argMax();
        assertNotNull(best, "an all-NaN CounterMap answers its first pair, never null");
        assertEquals(0, best.getFirst());
        assertEquals(0, best.getSecond());
    }
}
