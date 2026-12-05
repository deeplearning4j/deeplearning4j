/*
 * Copyright (c) Eclipse Deeplearning4j
 * SPDX-License-Identifier: Apache-2.0
 */
// Drift guard for the CUDA getPlanCaptureStats format (390bde c8d00128 item 3, 21efdc81).
//
// WHY: DspHandleDataModelTest.testCaptureStatsParse_CudaNativeString feeds a LITERAL string, so it guards the PARSER, not the native
// format. getPlanCaptureStats (NativeOps_dsp.cu) builds the real string with snprintf; CaptureStats.parse IGNORES unknown keys by design,
// so a one-sided rename (native key or Java key) would silently read 0 again. This pin reads the CUDA producer's snprintf format literal,
// substitutes a DISTINCT sentinel for every conversion, parses the result with the real CaptureStats.parse and requires every counter
// the Java record reads to come back as the sentinel of its own `key=%d` position: a rename on EITHER side reds it, with the key named.
//
// Self-check against the tree it was drafted on (read, not run): the format (NativeOps_dsp.cu:1046) starts
// "captured=%d(%dslots)|oomRetrying=%d(%dslots,maxRetry=%d)|permFailed=%d(%dslots)|nonCapt=%d(%dslots)|total=%d" so conversion indices
// are captured=0, oomRetrying=2, permFailed=5, nonCapt=7 and parse returns 100, 102, 105, 107.
//
// OOM-unit note: if the OOM unit lands (oomRetrying -> oomRetriesConsumed), change KEYS below and the CaptureStats field in the SAME save.
package org.eclipse.deeplearning4j.nd4j.autodiff.samediff.execution;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Arrays;
import java.util.regex.Matcher;
import java.util.regex.Pattern;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.nd4j.autodiff.samediff.execution.DspHandle.CaptureStats;

@Tag("source-lint")
class CaptureStatsNativeFormatPinTest {
    private static final String PRODUCER = "libnd4j/include/legacy/cuda/NativeOps_dsp.cu";
    private static final String SIGNATURE = "const char* getPlanCaptureStats(sd::Pointer planHandle)";
    private static final String SNPRINTF_PREFIX = "snprintf(buf, sizeof(buf),";
    private static final Pattern CONVERSION = Pattern.compile("%(?:zu|llu|d)");

    /** The four counters CaptureStats reads from the CUDA form. */
    private static final String[] KEYS = {"captured", "oomRetrying", "permFailed", "nonCapt"};

    private static String producerSource() throws Exception {
        return Files.readString(Path.of("..").toAbsolutePath().normalize().resolve(PRODUCER));
    }

    /** The concatenated adjacent string literals of the stats snprintf (the one that is not the "null" case). */
    private static String formatLiteral(String source) {
        int function = source.indexOf(SIGNATURE);
        assertTrue(function >= 0, SIGNATURE + " not found in " + PRODUCER);
        int cursor = function;
        while (true) {
            int call = source.indexOf(SNPRINTF_PREFIX, cursor);
            assertTrue(call >= 0, "no stats snprintf after " + SIGNATURE + " in " + PRODUCER);
            int position = call + SNPRINTF_PREFIX.length();
            while (Character.isWhitespace(source.charAt(position))) position++;
            StringBuilder literal = new StringBuilder();
            boolean sawLiteral = false;
            while (source.charAt(position) == '"') {
                sawLiteral = true;
                position++;
                while (source.charAt(position) != '"') {
                    if (source.charAt(position) == '\\') position++;
                    literal.append(source.charAt(position));
                    position++;
                }
                position++;
                while (Character.isWhitespace(source.charAt(position))) position++;
            }
            if (sawLiteral && !"null".contentEquals(literal)) return literal.toString();
            cursor = call + SNPRINTF_PREFIX.length();
        }
    }

    @Test
    void cudaStatsFormatCarriesEveryCounterTheJavaRecordReadsUnderTheSameKey() throws Exception {
        String format = formatLiteral(producerSource());

        StringBuilder substituted = new StringBuilder();
        int[] conversionOfKey = new int[KEYS.length];
        Arrays.fill(conversionOfKey, -1);
        Matcher conversions = CONVERSION.matcher(format);
        int index = 0;
        int last = 0;
        while (conversions.find()) {
            String before = format.substring(last, conversions.start());
            substituted.append(before).append(100 + index);
            for (int k = 0; k < KEYS.length; k++) {
                if (before.endsWith(KEYS[k] + "=") && (before.length() == KEYS[k].length() + 1
                        || before.charAt(before.length() - KEYS[k].length() - 2) == '|')) {
                    assertEquals(-1, conversionOfKey[k], "key '" + KEYS[k] + "' appears twice in the native format: " + format);
                    conversionOfKey[k] = index;
                }
            }
            last = conversions.end();
            index++;
        }
        substituted.append(format.substring(last));

        for (int k = 0; k < KEYS.length; k++) {
            assertTrue(conversionOfKey[k] >= 0, "the native stats format (" + PRODUCER + ") has no '" + KEYS[k]
                    + "=<conversion>' field that DspHandle.CaptureStats reads; format: " + format);
        }

        CaptureStats parsed = CaptureStats.parse(substituted.toString());
        assertEquals(100 + conversionOfKey[0], parsed.captured,
                "CaptureStats.captured does not read the native 'captured' field; string: " + substituted);
        assertEquals(100 + conversionOfKey[1], parsed.oomRetrying,
                "CaptureStats.oomRetrying does not read the native 'oomRetrying' field; string: " + substituted);
        assertEquals(100 + conversionOfKey[2], parsed.permFailed,
                "CaptureStats.permFailed does not read the native 'permFailed' field; string: " + substituted);
        assertEquals(100 + conversionOfKey[3], parsed.nonCapturable,
                "CaptureStats.nonCapturable does not read the native 'nonCapt' field; string: " + substituted);
    }
}
