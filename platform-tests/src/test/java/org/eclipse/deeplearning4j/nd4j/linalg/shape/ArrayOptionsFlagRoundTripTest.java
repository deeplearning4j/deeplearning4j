/* ******************************************************************************
 * Copyright (c) Eclipse Deeplearning4j contributors.
 * This program and the accompanying materials are made available under the
 * terms of the Apache License, Version 2.0 which is available at
 * https://www.apache.org/licenses/LICENSE-2.0.
 * SPDX-License-Identifier: Apache-2.0
 ******************************************************************************/
package org.eclipse.deeplearning4j.nd4j.linalg.shape;

import java.util.HashMap;
import java.util.Map;
import java.util.TreeSet;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.nd4j.common.tests.tags.NativeTag;
import org.nd4j.common.tests.tags.TagNames;
import org.nd4j.linalg.api.shape.options.ArrayOptionsHelper;
import org.nd4j.linalg.factory.Nd4j;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * The native ArrayOptions flag readers and writers keep the full 64-bit extra word (ADR-0141's ARRAY_ELIDED_OUTPUT
 * P0). {@code ArrayOptions::hasPropertyBitSet} once cast the word and the flag to int, so every flag at bit 32 and
 * above (ARRAY_COPY_OFFSET_INPUT_5..10, ARRAY_ELIDED_OUTPUT at 38, ARRAY_HAS_PADDED_BUFFER at 39) read as set on every
 * array, and {@code setPropertyBit}, which skips a flag the reader already sees, never wrote one: every eager output
 * then read as an elided placeholder that holds storage, and every array as padded. The native self-check
 * ({@code NativeOps#arrayOptionsFlagSelfCheckReport}) holds each reader to the raw word on a plain shape.
 */
@NativeTag
@Tag(TagNames.NDARRAY_INDEXING)
public class ArrayOptionsFlagRoundTripTest {

    private static final Pattern FLAG =
            Pattern.compile("^ARRAY_OPTIONS_FLAG (\\w+) bit=(-?\\d+) (ok|FAIL.*)$", Pattern.MULTILINE);
    private static final Pattern COPY_OFFSET =
            Pattern.compile("^ARRAY_OPTIONS_COPY_OFFSET input=(\\d+) bit=(-?\\d+) (ok|FAIL.*)$", Pattern.MULTILINE);
    private static final Pattern SUMMARY =
            Pattern.compile("^ARRAY_OPTIONS_SELF_CHECK passed=(\\d+) failed=(\\d+)$", Pattern.MULTILINE);

    private static String report() {
        String report = Nd4j.getNativeOps().arrayOptionsFlagSelfCheckReport();
        assertNotNull(report);
        assertFalse(report.contains("ARRAY_OPTIONS_SELF_CHECK_ERROR"), report);
        return report;
    }

    /** Flag name to its bit, for every ARRAY_OPTIONS_FLAG line, each asserted ok. */
    private static Map<String, Integer> flagBits(String report) {
        Map<String, Integer> bits = new HashMap<>();
        Matcher m = FLAG.matcher(report);
        while (m.find()) {
            assertEquals("ok", m.group(3), m.group(1) + "\n" + report);
            bits.put(m.group(1), Integer.parseInt(m.group(2)));
        }
        return bits;
    }

    @Test
    void everyFlagRoundTripsThroughTheNativeReaderAndWriterIncludingBits31To39() {
        String report = report();
        Map<String, Integer> bits = flagBits(report);
        // ARRAY_ALL_FLAGS: 24 type/layout flags, HAS_PADDED_BUFFER, IS_VIEW, NEEDS_COPY, 11 copy offsets, ELIDED_OUTPUT.
        assertEquals(39, bits.size(), report);
        TreeSet<Integer> high = new TreeSet<>();
        for (int bit : bits.values()) {
            assertTrue(bit >= 0, "every listed flag is exactly one bit\n" + report);
            if (bit >= 31) high.add(bit);
        }
        for (int bit = 31; bit <= 39; bit++) assertTrue(high.contains(bit), "bit " + bit + " is exercised\n" + report);
        // Native and Java name the same bits.
        assertEquals(Long.numberOfTrailingZeros(ArrayOptionsHelper.ARRAY_ELIDED_OUTPUT),
                (int) bits.get("ARRAY_ELIDED_OUTPUT"), report);
        assertEquals(Long.numberOfTrailingZeros(ArrayOptionsHelper.HAS_PADDED_BUFFER),
                (int) bits.get("ARRAY_HAS_PADDED_BUFFER"), report);
        assertEquals(Long.numberOfTrailingZeros(ArrayOptionsHelper.IS_VIEW), (int) bits.get("ARRAY_IS_VIEW"), report);
        for (int i = 0; i < ArrayOptionsHelper.ARRAY_COPY_OFFSET_INDEXES.length; i++)
            assertEquals(Long.numberOfTrailingZeros(ArrayOptionsHelper.ARRAY_COPY_OFFSET_INDEXES[i]),
                    (int) bits.get("ARRAY_COPY_OFFSET_INPUT_" + i), report);
    }

    @Test
    void copyOffsetsForInputs0To10ToggleAloneAndRestoreTheWord() {
        String report = report();
        Matcher m = COPY_OFFSET.matcher(report);
        int lines = 0;
        while (m.find()) {
            int input = Integer.parseInt(m.group(1));
            assertEquals(lines, input, report);
            assertEquals(Long.numberOfTrailingZeros(ArrayOptionsHelper.ARRAY_COPY_OFFSET_INDEXES[input]),
                    Integer.parseInt(m.group(2)), report);
            assertEquals("ok", m.group(3), "input " + input + "\n" + report);
            lines++;
        }
        assertEquals(11, lines, report);
    }

    @Test
    void aPlainArrayIsNeitherPaddedNorElidedAndThePaddedFlagIsWritten() {
        String report = report();
        assertTrue(report.contains("ARRAY_OPTIONS_PLAIN hasPaddedBuffer ok"), report);
        assertTrue(report.contains("ARRAY_OPTIONS_PLAIN elidedOutput ok"), report);
        assertTrue(report.contains("ARRAY_OPTIONS_PADDED flagAsPaddedBuffer ok"), report);
        Matcher summary = SUMMARY.matcher(report);
        assertTrue(summary.find(), report);
        assertEquals("0", summary.group(2), report);
        // 39 flags + 11 copy offsets + 3 plain/padded checks.
        assertEquals("53", summary.group(1), report);
    }
}
