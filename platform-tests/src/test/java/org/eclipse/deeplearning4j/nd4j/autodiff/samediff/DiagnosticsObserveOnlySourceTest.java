/*
 * Copyright (c) Eclipse Deeplearning4j
 * SPDX-License-Identifier: Apache-2.0
 */
package org.eclipse.deeplearning4j.nd4j.autodiff.samediff;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.TreeMap;
import java.util.TreeSet;
import java.util.regex.Matcher;
import java.util.regex.Pattern;
import java.util.stream.Stream;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.nd4j.common.tests.tags.TagNames;

/**
 * Source pins for INC-a446361bea71: enabling DSP diagnostics (any DSP_DIAG category, any level,
 * and the BUF_FP_RING fingerprint ring) must only observe. Diagnostic code reads buffer
 * addresses through the one observation accessor {@code dspObservedBuffer}
 * (graph/DspVerifyUtils.h) and never calls an accessor that can sync, allocate or migrate
 * ({@code NDArray::specialBuffer()}, {@code NDArray::buffer()}, {@code syncTo*}, {@code tick*}).
 *
 * <p>Environment debug/verbose mode is out of scope: it is the documented value-printing mode.
 *
 * <p>Scans comment- and literal-blanked text, so format strings and comments never match.
 */
@Tag("source-lint")
@Tag(TagNames.BACKEND_FREE)
class DiagnosticsObserveOnlySourceTest {

    private static final Path ROOT = Path.of("").toAbsolutePath().normalize().resolve("..").normalize();
    private static final String INCLUDE = "libnd4j/include";
    private static final String VERIFY_UTILS = "libnd4j/include/graph/DspVerifyUtils.h";
    private static final String HASH_UTILS = "libnd4j/include/graph/DspHashUtils.h";
    // INC-a446361bea71 item (iv), 390bde 2026-11-17: the portable command-list capture hash
    // (dataBuffer()->special(), no view offset) migrates after the trace of its paired
    // verify-before-replay hash. Remove this ratchet entry when it migrates.
    private static final String PENDING_PORTABLE_CAPTURE_HASH =
            "libnd4j/include/graph/impl/NativeDynamicShapePlan.cpp";
    private static final Set<String> EXTENSIONS =
            Set.of(".h", ".hpp", ".hXX", ".cpp", ".chpp", ".cu", ".cuh", ".mm");

    // INC-a446361bea71 (e), 390bde 2026-11-17: the autoregressive decode diagnostics read values
    // through state-moving accessors by design and are redesigned (with c658) in the next save.
    // Exact per-file counts of distinct violating lines, one map per scan: the test fails if one
    // rises (a new violation) OR falls (a fix that must lower its ratchet entry). Every other file
    // must have zero. The .cu macro-argument count is 0: its one ADDR site (MTP_TARGET_CARRY pos=)
    // reads through DSP_BUF in this save. The pin sees inline sites only; the redesign also covers
    // the readback helpers and local-bool gates it cannot see (slot12-site-classification 2.16).
    private static final Map<String, Integer> PENDING_DIAG_REDESIGN_MACRO_ARGS = Map.of(
            INCLUDE + "/ops/declarable/helpers/cuda/autoregressive_decode.cu", 0,
            INCLUDE + "/ops/declarable/helpers/cpu/autoregressive_decode.cpp", 6);
    private static final Map<String, Integer> PENDING_DIAG_REDESIGN_GATED_BLOCKS = Map.of(
            INCLUDE + "/ops/declarable/helpers/cuda/autoregressive_decode.cu", 11,
            INCLUDE + "/ops/declarable/helpers/cpu/autoregressive_decode.cpp", 4);

    // INC-a446361bea71 (f), 390bde 2026-11-17: raw-address accessor copies that consolidate onto
    // dspObservedBuffer / dspObservedHostBuffer in the next save. Each is defined exactly once, in
    // exactly the listed file; a moved, duplicated or removed copy must update this ratchet.
    private static final Map<String, String> PENDING_ACCESSOR_COPIES = new TreeMap<>(Map.ofEntries(
            Map.entry("extractDeviceAddrs", INCLUDE + "/graph/impl/NativeDynamicShapePlan_gpubackend.cu"),
            Map.entry("snapshotSpecialPointer", INCLUDE + "/graph/impl/SlotBufferOwnership.cpp"),
            Map.entry("residentDeviceAddress", INCLUDE + "/graph/impl/NativeDynamicShapePlan.cpp"),
            Map.entry("existingSpecialBuffer", INCLUDE + "/graph/DspAnalysisUtils.h"),
            Map.entry("deviceAddressWithoutMigration", INCLUDE + "/graph/NativeDynamicShapePlan.h"),
            Map.entry("diagDeviceAddress", INCLUDE + "/ops/declarable/helpers/cuda/autoregressive_decode.cu"),
            Map.entry("getOpaqueNDArrayPrimaryBufferNoSync", INCLUDE + "/legacy/impl/NativeOpsHelpers_Arrays.cpp"),
            Map.entry("getOpaqueNDArraySpecialBufferNoSync", INCLUDE + "/legacy/impl/NativeOpsHelpers_Arrays.cpp"),
            Map.entry("frozenOwnerToken", INCLUDE + "/execution/vulkan/VulkanDspDispatch.cpp"),
            Map.entry("logPointer", INCLUDE + "/graph/impl/NativeDynamicShapePlan_slotexec_cuda.cu"),
            Map.entry("rawSpecial", INCLUDE + "/helpers/impl/AttentionWorkspace.cpp")));

    private static final Pattern STATE_MOVING_CALL = Pattern.compile(
            "(?:->|\\.)\\s*(?:specialBuffer|buffer)\\s*\\(\\s*\\)"
                    + "|\\bsyncTo(?:Device|Host|Primary|Special)\\w*\\s*\\("
                    + "|\\btick(?:Read|Write)\\w*\\s*\\("
                    + "|\\bdspBuffer(?:Const)?\\s*\\("
                    + "|(?:->|\\.)\\s*e\\s*<");
    private static final Pattern DIAG_MACRO = Pattern.compile("\\b(?:DSP_DIAG\\w*|DSP_LIFECYCLE_\\w+)\\s*\\(");
    private static final Pattern IF_KEYWORD = Pattern.compile("\\bif\\s*\\(");
    private static final Pattern DIAG_GATE = Pattern.compile("\\bDSP_DIAG_ENABLED\\s*\\(|\\bfpRingEnabled_\\b");
    private static final Pattern DSP_BUF_DEFINE = Pattern.compile("^[ \\t]*#[ \\t]*define[ \\t]+DSP_BUF[ \\t]*\\(", Pattern.MULTILINE);
    private static final Pattern RETIRED_ACCESSORS =
            Pattern.compile("\\b(?:residentSpecialPointer|diagnosticSpecialPointer|computeSlotAddrHash)\\b");
    private static final Pattern RAW_ADDRESS_LAMBDA =
            Pattern.compile("\\[[^\\]\\n]*\\]\\s*\\(\\s*NDArray\\s*\\*\\s*\\w*\\s*\\)\\s*->\\s*void\\s*\\*");
    private static final Pattern SLOT_ADDR_HASH_CALL = Pattern.compile("\\bcomputeSegmentSlotAddrHash\\s*\\(");
    // INC-a446361bea71, 390bde 2026-11-17 (FINGERPRINT_BRIDGE_ARGS): the BUF_FP fingerprint bridges
    // enqueue a device read of the address they are given, so every caller passes an observed
    // address (DSP_BUF, or a local already read through it), never a state-moving accessor. The
    // bridges are called outside DSP_DIAG argument lists and DSP_DIAG_ENABLED blocks, which the two
    // scans above cannot see. A DataBuffer's identity read special() is out of scope here (the
    // DataBuffer-level observation follow-up); STATE_MOVING_CALL does not match it.
    private static final Pattern FINGERPRINT_BRIDGE_CALL = Pattern.compile(
            "\\b(?:recordBufFingerprintPublic|recordActiveMmulFingerprintTriplet"
                    + "|recordActiveMmulOutputFingerprint)\\s*\\(");
    // A parameter declaration inside the parentheses marks a declaration or definition, not a call.
    // The trailing \b keeps an argument such as intendedStream from reading as "int endedStream".
    private static final Pattern PARAMETER_DECLARATION =
            Pattern.compile("\\b(?:void|size_t|int|cudaStream_t)\\b\\s*\\*?\\s*\\w+\\s*[,)]");

    private static final Map<String, Source> SOURCES = new TreeMap<>();

    @BeforeAll
    static void loadSources() throws IOException {
        try (Stream<Path> files = Files.walk(ROOT.resolve(INCLUDE))) {
            for (Path file : (Iterable<Path>) files::iterator) {
                String rel = ROOT.relativize(file).toString().replace('\\', '/');
                if (!Files.isRegularFile(file) || rel.contains("/blasbuild/") || !hasSourceExtension(rel)) {
                    continue;
                }
                SOURCES.put(rel, new Source(Files.readString(file, StandardCharsets.UTF_8)));
            }
        }
        assertTrue(SOURCES.containsKey(VERIFY_UTILS), "Source walk did not find " + VERIFY_UTILS);
    }

    @Test
    void dspBufHasExactlyOneObservingDefinition() {
        List<String> definitions = new ArrayList<>();
        List<String> stateMoving = new ArrayList<>();
        SOURCES.forEach((rel, src) -> {
            Matcher m = DSP_BUF_DEFINE.matcher(src.blanked);
            while (m.find()) {
                String line = src.lineText(m.start());
                definitions.add(rel + ":" + src.lineOf(m.start()));
                if (line.contains("specialBuffer") || !line.contains("dspObservedBuffer")) {
                    stateMoving.add(rel + ":" + src.lineOf(m.start()) + ": " + line.trim());
                }
            }
        });
        assertEquals(1, definitions.size(),
                "DSP_BUF must have exactly one definition (in " + VERIFY_UTILS + "), found: " + definitions);
        assertTrue(definitions.get(0).startsWith(VERIFY_UTILS + ":"),
                "The one DSP_BUF definition must live in " + VERIFY_UTILS + ", found: " + definitions);
        assertTrue(stateMoving.isEmpty(),
                "DSP_BUF must expand to dspObservedBuffer, never specialBuffer(): " + stateMoving);
    }

    @Test
    void addressObservationHasOneAccessorAndOneHashBinding() {
        Source verify = SOURCES.get(VERIFY_UTILS);
        assertTrue(verify.blanked.contains("inline void* dspObservedBuffer(NDArray* arr)"),
                VERIFY_UTILS + " must define the observation accessor dspObservedBuffer");
        assertTrue(verify.blanked.contains("inline void* dspObservedHostBuffer(NDArray* arr)"),
                VERIFY_UTILS + " must define the host-mirror observation accessor dspObservedHostBuffer");
        assertTrue(Pattern.compile("^[ \\t]*#[ \\t]*define[ \\t]+DSP_HOST_BUF[ \\t]*\\([^)]*\\)[^\\n]*dspObservedHostBuffer",
                        Pattern.MULTILINE).matcher(verify.blanked).find(),
                VERIFY_UTILS + " must define DSP_HOST_BUF over dspObservedHostBuffer");
        assertTrue(verify.blanked.contains("dspObservedSlotAddrHash("),
                VERIFY_UTILS + " must define the one slot-address hash binding dspObservedSlotAddrHash");

        List<String> retired = new ArrayList<>();
        Map<String, Integer> rawLambdas = new TreeMap<>();
        Map<String, Integer> directHashCalls = new TreeMap<>();
        SOURCES.forEach((rel, src) -> {
            Matcher r = RETIRED_ACCESSORS.matcher(src.blanked);
            while (r.find()) {
                retired.add(rel + ":" + src.lineOf(r.start()) + ": " + r.group());
            }
            if (rel.startsWith(INCLUDE + "/graph/")) {
                int lambdas = countMatches(RAW_ADDRESS_LAMBDA, src.blanked);
                if (lambdas > 0) rawLambdas.put(rel, lambdas);
            }
            if (!rel.equals(VERIFY_UTILS) && !rel.equals(HASH_UTILS)) {
                int calls = countMatches(SLOT_ADDR_HASH_CALL, src.blanked);
                if (calls > 0) directHashCalls.put(rel, calls);
            }
        });
        assertTrue(retired.isEmpty(),
                "Duplicate address accessors / hash wrappers must be gone (use dspObservedBuffer / "
                        + "dspObservedSlotAddrHash): " + retired);
        assertEquals(Map.of(PENDING_PORTABLE_CAPTURE_HASH, 1), rawLambdas,
                "No raw-address NDArray* -> void* lambda may exist under " + INCLUDE + "/graph besides the "
                        + "pending (iv) portable capture hash; a migrated (iv) must drop its ratchet entry");
        assertEquals(Map.of(PENDING_PORTABLE_CAPTURE_HASH, 1), directHashCalls,
                "computeSegmentSlotAddrHash is bound to its accessor only in dspObservedSlotAddrHash; "
                        + "the only other call is the pending (iv) portable capture hash");
    }

    @Test
    void diagnosticMacroArgumentsOnlyObserve() {
        Map<String, Set<String>> violations = new TreeMap<>();
        SOURCES.forEach((rel, src) -> {
            Matcher m = DIAG_MACRO.matcher(src.blanked);
            while (m.find()) {
                if (src.lineText(m.start()).trim().startsWith("#")) continue;
                int open = m.end() - 1;
                int close = matchClose(src.blanked, open, '(', ')');
                String args = src.blanked.substring(open, close);
                recordStateMovingCalls(rel, src, open, args, violations);
            }
        });
        assertObserveOnly(violations, PENDING_DIAG_REDESIGN_MACRO_ARGS,
                "DSP_DIAG*/DSP_LIFECYCLE_* arguments must read addresses through "
                        + "DSP_BUF/DSP_HOST_BUF, never a sync/alloc/migrate/host-read accessor");
    }

    @Test
    void diagnosticsGatedBlocksOnlyObserve() {
        Map<String, Set<String>> violations = new TreeMap<>();
        SOURCES.forEach((rel, src) -> {
            Matcher m = IF_KEYWORD.matcher(src.blanked);
            while (m.find()) {
                if (m.start() > 0 && src.blanked.charAt(m.start() - 1) == '#') continue;
                int open = m.end() - 1;
                int close = matchClose(src.blanked, open, '(', ')');
                String condition = src.blanked.substring(open, close);
                if (!DIAG_GATE.matcher(condition).find()) continue;
                int bodyEnd = statementEnd(src.blanked, close);
                recordStateMovingCalls(rel, src, open, src.blanked.substring(open, bodyEnd), violations);
            }
        });
        assertObserveOnly(violations, PENDING_DIAG_REDESIGN_GATED_BLOCKS,
                "Blocks gated on DSP_DIAG_ENABLED(...) or fpRingEnabled_ must only observe");
    }

    @Test
    void fingerprintBridgeArgumentsOnlyObserve() {
        Map<String, Set<String>> violations = new TreeMap<>();
        int calls = 0;
        for (Map.Entry<String, Source> entry : SOURCES.entrySet()) {
            calls += scanFingerprintBridgeCalls(entry.getKey(), entry.getValue(), violations);
        }
        assertTrue(calls > 0, "The fingerprint-bridge scan parsed no call site under " + INCLUDE
                + "; the scan, not the tree, is broken");
        assertEquals(Map.of(), violations,
                "FINGERPRINT_BRIDGE_ARGS (" + calls + " calls parsed): recordBufFingerprintPublic / "
                        + "recordActiveMmulFingerprintTriplet / recordActiveMmulOutputFingerprint arguments "
                        + "must be observed addresses (DSP_BUF), never a sync/alloc/migrate/host-read accessor");
    }

    @Test
    void fingerprintBridgeScanParsesMultiLineCallsAndSkipsDeclarations() {
        Source synthetic = new Source(String.join("\n",
                "void NativeDynamicShapePlan::recordBufFingerprintPublic(cudaStream_t stream, int step,",
                "                                                        const void* devPtr, size_t numBytes) {}",
                "  // recordBufFingerprintPublic(s, 0, 1, x->specialBuffer(), 4);",
                "  recordBufFingerprintPublic(s, 0, 1,",
                "      db->special(), x->dataBuffer() != nullptr ? 4 : 0);",
                "  graph::recordActiveMmulOutputFingerprint(",
                "      ordinal, C->specialBuffer(),",
                "      sizeBytes, intendedStream, voidCount);"));
        Map<String, Set<String>> violations = new TreeMap<>();
        int calls = scanFingerprintBridgeCalls("synthetic.cu", synthetic, violations);
        assertEquals(2, calls,
                "The scan must parse both multi-line calls (arguments named like a type prefix, e.g. "
                        + "intendedStream, are not parameter declarations) and skip the definition and the "
                        + "commented call");
        assertEquals(Map.of("synthetic.cu", Set.of("synthetic.cu:7: ordinal, C->specialBuffer(),")), violations,
                "Only the state-moving argument may be reported; DataBuffer::special() and dataBuffer() are not");
    }

    @Test
    void rawAddressAccessorCopiesAreRatcheted() {
        Map<String, Map<String, Integer>> found = new TreeMap<>();
        PENDING_ACCESSOR_COPIES.keySet().forEach(name -> {
            Pattern definition = Pattern.compile("\\b" + name
                    + "\\s*(?:\\([^;{()]*\\)\\s*(?:const\\s*)?(?:->\\s*[\\w:*&\\s]+?)?\\{|=\\s*\\[)");
            Map<String, Integer> perFile = new TreeMap<>();
            SOURCES.forEach((rel, src) -> {
                int n = countMatches(definition, src.blanked);
                if (n > 0) perFile.put(rel, n);
            });
            found.put(name, perFile);
        });
        Map<String, Map<String, Integer>> expected = new TreeMap<>();
        PENDING_ACCESSOR_COPIES.forEach((name, file) -> expected.put(name, Map.of(file, 1)));
        assertEquals(expected, found,
                "INC-a446361bea71 (f): raw-address accessor copies consolidate onto dspObservedBuffer/"
                        + "dspObservedHostBuffer. Each listed copy must be defined once, in its listed file; "
                        + "a consolidated copy must drop its PENDING_ACCESSOR_COPIES entry");
    }

    private static void assertObserveOnly(Map<String, Set<String>> violations, Map<String, Integer> ratchet,
                                          String rule) {
        Map<String, Integer> pending = new TreeMap<>();
        List<String> pendingSites = new ArrayList<>();
        List<String> unexpected = new ArrayList<>();
        violations.forEach((rel, sites) -> {
            if (ratchet.containsKey(rel)) {
                pending.put(rel, sites.size());
                pendingSites.addAll(sites);
            } else {
                unexpected.addAll(sites);
            }
        });
        ratchet.keySet().forEach(rel -> pending.putIfAbsent(rel, 0));
        Map<String, Integer> expectedPending = new TreeMap<>(ratchet);
        StringBuilder failure = new StringBuilder();
        if (!unexpected.isEmpty()) {
            failure.append(rule).append(" (").append(unexpected.size()).append("):\n")
                    .append(String.join("\n", unexpected)).append('\n');
        }
        if (!expectedPending.equals(pending)) {
            failure.append("INC-a446361bea71 (e): the autoregressive decode diagnostics are ratcheted at exact "
                            + "counts until their redesign; a fixed site must lower its ratchet count. Expected ")
                    .append(expectedPending).append(", found ").append(pending)
                    .append(". Sites:\n").append(String.join("\n", pendingSites));
        }
        assertTrue(failure.length() == 0, failure.toString());
    }

    private static void recordStateMovingCalls(String rel, Source src, int base, String region,
                                               Map<String, Set<String>> out) {
        Matcher call = STATE_MOVING_CALL.matcher(region);
        while (call.find()) {
            int at = base + call.start();
            out.computeIfAbsent(rel, k -> new TreeSet<>())
                    .add(rel + ":" + src.lineOf(at) + ": " + src.lineText(at).trim());
        }
    }

    /** Records state-moving arguments of every fingerprint-bridge call; returns the number of calls parsed. */
    private static int scanFingerprintBridgeCalls(String rel, Source src, Map<String, Set<String>> out) {
        int calls = 0;
        Matcher m = FINGERPRINT_BRIDGE_CALL.matcher(src.blanked);
        while (m.find()) {
            int open = m.end() - 1;
            int close = matchClose(src.blanked, open, '(', ')');
            String args = src.blanked.substring(open, close);
            if (PARAMETER_DECLARATION.matcher(args).find()) continue;
            calls++;
            recordStateMovingCalls(rel, src, open, args, out);
        }
        return calls;
    }

    private static boolean hasSourceExtension(String rel) {
        int dot = rel.lastIndexOf('.');
        return dot >= 0 && EXTENSIONS.contains(rel.substring(dot));
    }

    private static int countMatches(Pattern pattern, String text) {
        Matcher m = pattern.matcher(text);
        int n = 0;
        while (m.find()) n++;
        return n;
    }

    /** Index just past the bracket matching the one at {@code open}; end of text when unbalanced. */
    private static int matchClose(String text, int open, char openCh, char closeCh) {
        int depth = 0;
        for (int i = open; i < text.length(); i++) {
            char c = text.charAt(i);
            if (c == openCh) {
                depth++;
            } else if (c == closeCh && --depth == 0) {
                return i + 1;
            }
        }
        return text.length();
    }

    /** End of the statement or brace block that follows an if-condition ending at {@code from}. */
    private static int statementEnd(String text, int from) {
        int i = from;
        while (i < text.length() && Character.isWhitespace(text.charAt(i))) i++;
        if (i < text.length() && text.charAt(i) == '{') {
            return matchClose(text, i, '{', '}');
        }
        int semi = text.indexOf(';', i);
        return semi < 0 ? text.length() : semi + 1;
    }

    /** Source text with comments and string/char literals blanked to spaces; newlines kept. */
    private static final class Source {
        final String blanked;
        final int[] lineStarts;

        Source(String raw) {
            this.blanked = blankCommentsAndLiterals(raw);
            List<Integer> starts = new ArrayList<>();
            starts.add(0);
            for (int i = 0; i < blanked.length(); i++) {
                if (blanked.charAt(i) == '\n') starts.add(i + 1);
            }
            this.lineStarts = starts.stream().mapToInt(Integer::intValue).toArray();
        }

        int lineOf(int index) {
            int pos = Arrays.binarySearch(lineStarts, index);
            return (pos >= 0 ? pos : -pos - 2) + 1;
        }

        String lineText(int index) {
            int line = lineOf(index) - 1;
            int start = lineStarts[line];
            int end = line + 1 < lineStarts.length ? lineStarts[line + 1] - 1 : blanked.length();
            return blanked.substring(start, end);
        }

        private static String blankCommentsAndLiterals(String s) {
            StringBuilder out = new StringBuilder(s.length());
            int n = s.length();
            int i = 0;
            while (i < n) {
                char c = s.charAt(i);
                char next = i + 1 < n ? s.charAt(i + 1) : '\0';
                int end;
                if (c == '/' && next == '/') {
                    end = s.indexOf('\n', i);
                    end = end < 0 ? n : end;
                } else if (c == '/' && next == '*') {
                    end = s.indexOf("*/", i + 2);
                    end = end < 0 ? n : end + 2;
                } else if (c == 'R' && next == '"' && (i == 0 || !isIdentifierChar(s.charAt(i - 1)))) {
                    int paren = s.indexOf('(', i + 2);
                    if (paren < 0) {
                        end = n;
                    } else {
                        String terminator = ")" + s.substring(i + 2, paren) + "\"";
                        end = s.indexOf(terminator, paren);
                        end = end < 0 ? n : end + terminator.length();
                    }
                } else if (c == '"' || (c == '\'' && (i == 0 || !Character.isLetterOrDigit(s.charAt(i - 1))))) {
                    int j = i + 1;
                    while (j < n && s.charAt(j) != c && s.charAt(j) != '\n') {
                        if (s.charAt(j) == '\\') j++;
                        j++;
                    }
                    end = Math.min(n, j + 1);
                } else {
                    out.append(c);
                    i++;
                    continue;
                }
                for (int k = i; k < end; k++) {
                    out.append(s.charAt(k) == '\n' ? '\n' : ' ');
                }
                i = end;
            }
            return out.toString();
        }

        private static boolean isIdentifierChar(char c) {
            return Character.isLetterOrDigit(c) || c == '_';
        }
    }
}
