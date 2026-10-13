/* ******************************************************************************
 * This program and the accompanying materials are made available under the
 * terms of the Apache License, Version 2.0 which is available at
 * https://www.apache.org/licenses/LICENSE-2.0.
 * SPDX-License-Identifier: Apache-2.0
 ******************************************************************************/
package org.eclipse.deeplearning4j.nd4j.linalg.api.buffer;

import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.Timeout;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.common.tests.tags.NativeTag;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.nativeblas.NativeOps;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.HashSet;
import java.util.List;
import java.util.Set;
import java.util.stream.IntStream;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.*;
import static org.junit.jupiter.params.provider.Arguments.arguments;

/**
 * PipelineScheduler schedule generation, through {@code NativeOps.pipelineSchedulerSchedule}. The executor runs the
 * forward entries, then the backward entries, in list order on one thread, so the list must hold every
 * (stage, micro-batch) forward and backward exactly once in dependency order. Before the fix 1F1B (and the
 * schedules that fall back to it) dropped and duplicated passes: with 2 stages and 1 micro-batch stage 1's backward
 * was missing.
 */
@NativeTag
@Timeout(60)
public class PipelineSchedulerScheduleTest {
    private static final int GPIPE = 0, ONE_F_ONE_B = 1, INTERLEAVED_1F1B = 2, ZERO_BUBBLE = 3, ASYNC = 4;
    private static final int FIELDS = 4; // timeStep, stageId, microBatchId, isForward
    private static final int[][] SIZES = {{1, 1}, {1, 4}, {2, 1}, {2, 2}, {2, 4}, {3, 2}, {3, 7}, {4, 1}, {4, 2},
            {4, 4}, {4, 8}, {8, 3}};

    private NativeOps ops;

    @BeforeEach
    void setUp() {
        ops = Nd4j.getNativeOps();
        ops.clearLastError();
    }

    static Stream<Arguments> sizes() {
        return Arrays.stream(SIZES).map(sm -> arguments(sm[0], sm[1]));
    }

    static Stream<Arguments> sizesAndSchedules() {
        return Arrays.stream(SIZES).flatMap(sm -> IntStream.of(GPIPE, ONE_F_ONE_B, INTERLEAVED_1F1B, ZERO_BUBBLE, ASYNC)
                .mapToObj(kind -> arguments(sm[0], sm[1], kind)));
    }

    @ParameterizedTest(name = "stages={0}, microBatches={1}, schedule={2}")
    @MethodSource("sizesAndSchedules")
    void everyPassRunsOnceAfterWhatItDependsOn(int stages, int microBatches, int kind) {
        int[][] entries = schedule(stages, microBatches, kind);
        assertEquals(2 * stages * microBatches, entries.length, "one forward and one backward per stage and micro-batch");

        int[][][] position = new int[2][stages][microBatches]; // [0] forward, [1] backward
        int[][][] time = new int[2][stages][microBatches];
        for (int[][] perDirection : position) for (int[] row : perDirection) Arrays.fill(row, -1);
        Set<Long> busy = new HashSet<>();
        int previousTime = Integer.MIN_VALUE;
        for (int i = 0; i < entries.length; i++) {
            int t = entries[i][0], s = entries[i][1], mb = entries[i][2], forward = entries[i][3];
            assertTrue(s >= 0 && s < stages, "stage out of range: " + describe(entries[i]));
            assertTrue(mb >= 0 && mb < microBatches, "micro-batch out of range: " + describe(entries[i]));
            assertTrue(forward == 0 || forward == 1, "isForward: " + describe(entries[i]));
            int dir = forward == 1 ? 0 : 1;
            assertEquals(-1, position[dir][s][mb], "duplicate " + describe(entries[i]));
            assertTrue(t >= previousTime, "time steps must not decrease along the list at " + describe(entries[i]));
            previousTime = t;
            assertTrue(busy.add(((long) t << 32) | s), "stage " + s + " runs two passes at t=" + t);
            position[dir][s][mb] = i;
            time[dir][s][mb] = t;
        }
        for (int s = 0; s < stages; s++) {
            for (int mb = 0; mb < microBatches; mb++) {
                assertNotEquals(-1, position[0][s][mb], "missing F(" + s + "," + mb + ")");
                assertNotEquals(-1, position[1][s][mb], "missing B(" + s + "," + mb + ")");
                assertBefore(position, time, 0, s, mb, 1, s, mb);
                if (s > 0) assertBefore(position, time, 0, s - 1, mb, 0, s, mb);
                if (s < stages - 1) assertBefore(position, time, 1, s + 1, mb, 1, s, mb);
            }
        }
    }

    @ParameterizedTest(name = "stages={0}, microBatches={1}")
    @MethodSource("sizes")
    void oneFOneBRunsWarmupSteadyStateAndCooldownOnEveryStage(int stages, int microBatches) {
        int[][] entries = schedule(stages, microBatches, ONE_F_ONE_B);
        for (int s = 0; s < stages; s++) {
            int warmup = Math.min(stages - s - 1, microBatches);
            List<String> expected = new ArrayList<>();
            for (int mb = 0; mb < warmup; mb++) expected.add("F" + mb);
            for (int i = 0; i < microBatches - warmup; i++) {
                expected.add("F" + (warmup + i));
                expected.add("B" + i);
            }
            for (int mb = microBatches - warmup; mb < microBatches; mb++) expected.add("B" + mb);
            List<String> actual = new ArrayList<>();
            for (int[] e : entries) if (e[1] == s) actual.add((e[3] == 1 ? "F" : "B") + e[2]);
            assertEquals(expected, actual, "stage " + s);
        }
        int slots = Arrays.stream(entries).mapToInt(e -> e[0]).max().orElse(-1) + 1;
        assertEquals(2 * (microBatches + stages - 1), slots, "1F1B with one slot per pass takes 2(M + S - 1) slots");
    }

    @Test
    void twoStagesOneMicroBatchRunsBothBackwardsLastStageFirst() {
        int[][] entries = schedule(2, 1, ONE_F_ONE_B);
        assertArrayEquals(new int[][] {{0, 0, 0, 1}, {1, 1, 0, 1}, {2, 1, 0, 0}, {3, 0, 0, 0}}, entries);
    }

    @Test
    void invalidArgumentsFailClosed() {
        int[] out = new int[64];
        try {
            assertEquals(-1, ops.pipelineSchedulerSchedule(0, 1, ONE_F_ONE_B, out, 16));
            assertNotEquals(0, ops.lastErrorCode());
            ops.clearLastError();
            assertEquals(-1, ops.pipelineSchedulerSchedule(2, 0, ONE_F_ONE_B, out, 16));
            assertNotEquals(0, ops.lastErrorCode());
            ops.clearLastError();
            assertEquals(-1, ops.pipelineSchedulerSchedule(2, 2, 99, out, 16));
            assertNotEquals(0, ops.lastErrorCode());
        } finally {
            ops.clearLastError();
        }
    }

    private int[][] schedule(int stages, int microBatches, int kind) {
        int capacity = 4 * stages * microBatches; // twice the expected count, so extra entries show up in the count
        int[] out = new int[capacity * FIELDS];
        int count = ops.pipelineSchedulerSchedule(stages, microBatches, kind, out, capacity);
        assertEquals(0, ops.lastErrorCode(), ops.lastErrorMessage());
        assertTrue(count >= 0 && count <= capacity, "entry count " + count);
        int[][] entries = new int[count][];
        for (int i = 0; i < count; i++) entries[i] = Arrays.copyOfRange(out, i * FIELDS, (i + 1) * FIELDS);
        return entries;
    }

    private static void assertBefore(int[][][] position, int[][][] time, int dirA, int sA, int mbA,
                                     int dirB, int sB, int mbB) {
        String a = (dirA == 0 ? "F(" : "B(") + sA + "," + mbA + ")";
        String b = (dirB == 0 ? "F(" : "B(") + sB + "," + mbB + ")";
        assertTrue(position[dirA][sA][mbA] < position[dirB][sB][mbB], a + " must precede " + b + " in the list");
        assertTrue(time[dirA][sA][mbA] < time[dirB][sB][mbB], a + " must finish in an earlier time step than " + b);
    }

    private static String describe(int[] e) {
        return (e[3] == 1 ? "F(" : "B(") + e[1] + "," + e[2] + ")@t" + e[0];
    }
}
