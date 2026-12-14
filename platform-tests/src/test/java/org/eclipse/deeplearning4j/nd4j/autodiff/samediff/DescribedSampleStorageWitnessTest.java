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

import lombok.extern.slf4j.Slf4j;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.diagnostics.DspDiagnostics;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Nd4j;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.HashMap;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.regex.Matcher;
import java.util.regex.Pattern;
import java.util.stream.Collectors;

import static org.junit.jupiter.api.Assertions.fail;
import static org.junit.jupiter.api.Assumptions.assumeFalse;

/**
 * Witness for the scalar DataBuffer churn of the first helper lookup (rulings 325c3bd7, 59079c77, a62b718e).
 *
 * <p>Every helper lookup runs the pending deferred helper providers once, inside whichever call looks a helper up
 * first (PlatformHelperProviders.cpp). The CPU-MLIR provider describes a sample of every row at every dtype it
 * probes. Built on fresh storage, each description allocated and freed a DataBuffer per operand, about 93k in all,
 * enough to wrap the diagnostic ring. Described samples now borrow pooled storage.
 *
 * <p>The window is the span between the first {@code HELPER_PROVIDER_RUN begin} and the last
 * {@code HELPER_PROVIDER_RUN end} event. Inside it, no {@code DB_DELETE_BUFFERS} event may free storage
 * ({@code owns=1}). The pool's own buffers are reported ({@code DESCRIBE_SAMPLE_POOL new buffer}), and the ring must
 * hold every event the scope recorded.
 *
 * <p>Must be the first code in its JVM to look a helper up: run it alone,
 * {@code -Dtest=DescribedSampleStorageWitnessTest}.
 */
@Slf4j
@Tag("dsp")
@DisplayName("KernelSpec: the first helper lookup describes samples without freeing sample storage")
public class DescribedSampleStorageWitnessTest {

    /** DSP_DIAG_RING_SIZE (DspDiagnostics.h): getJsonReport() dumps only the newest this-many events. */
    private static final int RING_SIZE = 65536;
    private static final Pattern CATEGORY_EVENTS = Pattern.compile("\"([A-Z_]+)\": \\{ \"events\": (\\d+)");
    private static final Pattern MESSAGE = Pattern.compile("\"message\": \"((?:[^\"\\\\]|\\\\.)*)\"");
    private static final Pattern PROVIDER_BEGIN = Pattern.compile("^HELPER_PROVIDER_RUN begin: provider=(.*) phase=");
    private static final Pattern PROVIDER_END = Pattern.compile("^HELPER_PROVIDER_RUN end: provider=(.*) phase=");
    private static final Pattern DB_DELETE = Pattern.compile("^DB_DELETE_BUFFERS: db=\\S+ bytes=(-?\\d+) owns=([01])");
    private static final Pattern POOL_NEW = Pattern.compile("^DESCRIBE_SAMPLE_POOL new buffer: .*entries=(\\d+)");

    @Test
    public void firstHelperLookupFreesNoSampleStorage() {
        assumeFalse(Nd4j.getBackend().getClass().getSimpleName().contains("Vulkan"),
                "Vulkan backend has no deferred PlatformHelper providers");
        String report;
        try (DspDiagnostics.Scope ignored = DspDiagnostics.scope(DspDiagnostics.MEMORY)) {
            DspDiagnostics.clear();
            // The process's first declarable op looks a helper up, and that lookup runs every deferred provider.
            SameDiff sd = SameDiff.create();
            SDVariable x = sd.placeHolder("x", DataType.FLOAT, 2, 3);
            sd.concat("c", 0, x, x);
            Map<String, INDArray> inputs = new LinkedHashMap<>();
            inputs.put("x", Nd4j.linspace(DataType.FLOAT, 1, 6, 1).reshape(2, 3));
            INDArray c = sd.output(inputs, "c").get("c");
            sd.close();
            if (c == null || !Arrays.equals(c.shape(), new long[] {4, 3})) {
                fail("concat produced " + (c == null ? "null" : Arrays.toString(c.shape())) + ", expected [4, 3]");
            }
            report = DspDiagnostics.getJsonReport();
        }
        List<String> messages = new ArrayList<>();
        Matcher message = MESSAGE.matcher(report == null ? "" : report);
        while (message.find()) messages.add(message.group(1));

        List<String> failures = new ArrayList<>();
        checkRingComplete(report, messages, failures);

        int first = -1;
        int last = -1;
        int begins = 0;
        int ends = 0;
        List<String> providers = new ArrayList<>();
        for (int i = 0; i < messages.size(); i++) {
            Matcher m = PROVIDER_BEGIN.matcher(messages.get(i));
            if (m.find()) {
                begins++;
                providers.add(m.group(1));
                if (first < 0) first = i;
            }
            if (PROVIDER_END.matcher(messages.get(i)).find()) {
                ends++;
                last = i;
            }
        }
        if (first < 0) {
            fail("no HELPER_PROVIDER_RUN event: the deferred providers ran before the scope opened. Run this class"
                    + " alone in a fresh fork (-Dtest=DescribedSampleStorageWitnessTest). " + failures);
        }
        if (begins != ends || last < first) {
            failures.add("provider runs do not close: " + begins + " begin, " + ends + " end events");
        }

        long owning = 0;
        long storageless = 0;
        long ownedBytes = 0;
        long poolEntries = 0;
        Map<String, Integer> owningByPhase = new HashMap<>();
        String phase = "(window start)";
        for (int i = first; i <= last && i < messages.size(); i++) {
            String text = messages.get(i);
            Matcher delete = DB_DELETE.matcher(text);
            if (delete.find()) {
                if ("1".equals(delete.group(2))) {
                    owning++;
                    ownedBytes += Long.parseLong(delete.group(1));
                    owningByPhase.merge(phase, 1, Integer::sum);
                } else {
                    storageless++;
                }
                continue;
            }
            Matcher pool = POOL_NEW.matcher(text);
            if (pool.find()) poolEntries = Math.max(poolEntries, Long.parseLong(pool.group(1)));
            phase = normalizedPrefix(text);
        }
        log.info("first-lookup window: events {}..{}, providers {}; DB_DELETE_BUFFERS owns=1: {} ({} bytes),"
                + " owns=0: {}; describe-sample pool entries: {}", first, last, providers, owning, ownedBytes,
                storageless, poolEntries);

        if (owning != 0) {
            failures.add(owning + " DataBuffers freed storage (" + ownedBytes + " bytes) inside the provider walk;"
                    + " by preceding event: " + top(owningByPhase));
        }
        if (!failures.isEmpty()) {
            fail(failures.size() + " failures:\n" + String.join("\n", failures));
        }
    }

    private static void checkRingComplete(String report, List<String> messages, List<String> failures) {
        long recorded = 0;
        Map<String, Long> perCategory = new LinkedHashMap<>();
        Matcher m = CATEGORY_EVENTS.matcher(report == null ? "" : report);
        while (m.find()) {
            long events = Long.parseLong(m.group(2));
            perCategory.put(m.group(1), events);
            recorded += events;
        }
        log.info("diagnostic ring: recorded={} dumped={} ringSize={} perCategory={}", recorded, messages.size(),
                RING_SIZE, perCategory);
        if (recorded != messages.size()) {
            failures.add((recorded > RING_SIZE ? "RING WRAPPED" : "RING INCOMPLETE") + ": recorded " + recorded
                    + " events " + perCategory + " but the report holds " + messages.size() + " (ring " + RING_SIZE
                    + "); the window below is incomplete");
        }
    }

    /** The first four words with addresses and numbers folded, so distinct buffers and counts group together. */
    private static String normalizedPrefix(String text) {
        String folded = text.replaceAll("0x[0-9a-fA-F]+", "0x#").replaceAll("[0-9]+", "#");
        String[] words = folded.split(" ", 5);
        return String.join(" ", Arrays.copyOf(words, Math.min(4, words.length)));
    }

    private static List<String> top(Map<String, Integer> counts) {
        return counts.entrySet().stream()
                .sorted(Map.Entry.<String, Integer>comparingByValue().reversed())
                .limit(8)
                .map(e -> e.getKey() + "=" + e.getValue())
                .collect(Collectors.toList());
    }
}
