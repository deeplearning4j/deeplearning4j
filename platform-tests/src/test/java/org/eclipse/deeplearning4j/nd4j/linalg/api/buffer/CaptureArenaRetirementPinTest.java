/*
 * Copyright (c) Eclipse Deeplearning4j
 * SPDX-License-Identifier: Apache-2.0
 */
package org.eclipse.deeplearning4j.nd4j.linalg.api.buffer;

import org.junit.jupiter.api.Test;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.regex.Matcher;
import java.util.regex.Pattern;
import java.util.stream.Collectors;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Source pins for INC-30effbd0a500: the CudaMemoryPool capture-constant arena is retired, and
 * {@code CudaMemoryPool::allocate} no longer calls {@code resolveCaptureStream}.
 *
 * <p>The arena had no allocator ({@code allocateFromCaptureArena} had no callers), so its single 64MB block per device was
 * idle memory and {@code isInCaptureArena} could never match. {@code allocate} returns a capture-workspace block or throws
 * whenever {@code tl_graphExecutionActive} is set, so the capture-stream resolution is dead there; the helper stays for the
 * {@code free} paths, where the flag can be set with no workspace installed.
 *
 * <p>The ABSENT patterns fail on the pre-retirement tree (the message lists the files). The PRESENT patterns are the live
 * siblings and catch an over-eager deletion. Only identifiers are pinned: the word "arena" is also used in unrelated libnd4j
 * text (for example handle-owned capture workspaces registered through registerCaptureWorkspace), so it is not banned.
 */
class CaptureArenaRetirementPinTest {
    private static final Pattern SOURCE = Pattern.compile(".*\\.(h|hpp|hXX|chpp|cpp|cu|cuh|in|cmake|cxx)$");
    private static final String POOL_CU = "include/memory/cuda/CudaMemoryPool.cu";
    private static final String POOL_H = "include/memory/cuda/CudaMemoryPool.h";
    private static final Pattern ALLOCATE_SIGNATURE = Pattern.compile(
            "void\\*\\s+CudaMemoryPool::allocate\\s*\\(\\s*size_t\\s+size\\s*,\\s*int\\s+deviceId\\s*,"
                    + "\\s*cudaStream_t\\s+stream\\s*,\\s*int\\*\\s*actualDeviceId\\s*\\)");

    private static Path root() {
        Path root = Path.of("").toAbsolutePath();
        while (root != null && !Files.isDirectory(root.resolve("libnd4j"))) root = root.getParent();
        if (root == null) throw new IllegalStateException("libnd4j source root not found");
        return root;
    }

    private static Map<Path, String> sources() throws IOException {
        Path libnd4j = root().resolve("libnd4j");
        Map<Path, String> out = new LinkedHashMap<>();
        for (String dir : new String[]{"include", "cmake"}) {
            try (Stream<Path> walk = Files.walk(libnd4j.resolve(dir))) {
                for (Path p : walk.filter(Files::isRegularFile)
                        .filter(p -> SOURCE.matcher(p.getFileName().toString()).matches())
                        .collect(Collectors.toList())) {
                    String rel = libnd4j.relativize(p).toString();
                    if (rel.contains("blasbuild") || rel.contains("/target/")) continue;
                    out.put(libnd4j.relativize(p), Files.readString(p));
                }
            }
        }
        return out;
    }

    private static List<String> hits(Map<Path, String> sources, String fileSuffix, Pattern pattern) {
        List<String> hits = new ArrayList<>();
        for (Map.Entry<Path, String> e : sources.entrySet()) {
            if (fileSuffix != null && !e.getKey().toString().endsWith(fileSuffix)) continue;
            Matcher m = pattern.matcher(e.getValue());
            int count = 0;
            while (m.find()) count++;
            if (count > 0) hits.add(e.getKey() + " (" + count + ")");
        }
        return hits;
    }

    private static void absent(Map<Path, String> sources, String id, String fileSuffix, String regex) {
        List<String> found = hits(sources, fileSuffix, Pattern.compile(regex));
        assertTrue(found.isEmpty(), id + " /" + regex + "/ must be absent; found in: " + found);
    }

    private static void present(Map<Path, String> sources, String id, String fileSuffix, String regex) {
        assertFalse(hits(sources, fileSuffix, Pattern.compile(regex)).isEmpty(),
                id + " /" + regex + "/ must remain in " + fileSuffix);
    }

    private static String sourceOf(Map<Path, String> sources, String fileSuffix) {
        for (Map.Entry<Path, String> e : sources.entrySet()) {
            if (e.getKey().toString().endsWith(fileSuffix)) return e.getValue();
        }
        throw new IllegalStateException("source not found: " + fileSuffix);
    }

    private static int count(String text, Pattern pattern) {
        Matcher m = pattern.matcher(text);
        int count = 0;
        while (m.find()) count++;
        return count;
    }

    /** Index just past the closing quote of the string or char literal that starts at {@code start}. */
    private static int skipLiteral(String s, int start) {
        char quote = s.charAt(start);
        int i = start + 1;
        while (i < s.length()) {
            char c = s.charAt(i);
            if (c == '\\') {
                i += 2;
                continue;
            }
            if (c == quote) return i + 1;
            i++;
        }
        return s.length();
    }

    /**
     * Text of the first function body that follows {@code signature}, from its opening brace to the matching closing brace.
     * Braces inside comments and string or char literals are ignored. Preprocessor branches are not understood: a body whose
     * #if/#else arms open braces unevenly would be mis-extracted, which the callers' sanity checks detect.
     */
    private static String functionBody(String source, Pattern signature) {
        Matcher m = signature.matcher(source);
        assertTrue(m.find(), "function signature not found: " + signature);
        int open = source.indexOf('{', m.end());
        assertTrue(open >= 0, "no body after signature: " + signature);
        int depth = 0;
        int i = open;
        int n = source.length();
        while (i < n) {
            char c = source.charAt(i);
            if (c == '/' && i + 1 < n && source.charAt(i + 1) == '/') {
                int eol = source.indexOf('\n', i);
                if (eol < 0) break;
                i = eol + 1;
                continue;
            }
            if (c == '/' && i + 1 < n && source.charAt(i + 1) == '*') {
                int end = source.indexOf("*/", i + 2);
                if (end < 0) break;
                i = end + 2;
                continue;
            }
            if (c == '"' || c == '\'') {
                i = skipLiteral(source, i);
                continue;
            }
            if (c == '{') {
                depth++;
            } else if (c == '}') {
                depth--;
                if (depth == 0) return source.substring(open, i + 1);
            }
            i++;
        }
        throw new IllegalStateException("unbalanced braces after signature: " + signature);
    }

    @Test
    void captureArenaIsGone() throws Exception {
        Map<Path, String> s = sources();
        absent(s, "A1", null, "\\bensureCaptureArena\\b");
        absent(s, "A2", null, "\\bisInCaptureArena\\b");
        absent(s, "A3", null, "\\ballocateFromCaptureArena\\b");
        absent(s, "A4", null, "\\bcaptureArenaBlocks_\\b");
        absent(s, "A5", null, "\\bcaptureArenaMutex_\\b");
        absent(s, "A6", null, "\\bARENA_BYTES\\b");
        absent(s, "A7", null, "\\bArenaBlock\\b");
        absent(s, "A8", POOL_CU, "preallocated arena");
        absent(s, "A9", POOL_CU, "\"capture-arena\"");
    }

    @Test
    void allocateNoLongerResolvesCaptureStream() throws Exception {
        Map<Path, String> s = sources();
        String pool = sourceOf(s, POOL_CU);
        String body = functionBody(pool, ALLOCATE_SIGNATURE);
        // Sanity: the extraction must span the whole function (the first and last statements of allocate()).
        assertTrue(body.contains("tl_dspWarmupAllocationTracking"), "allocate body must start at the top of allocate()");
        assertTrue(body.contains("streamOrderedMalloc(&ptr, size, allocStream)"),
                "allocate body must reach the main stream-ordered allocation (extraction stopped early)");
        assertTrue(body.contains("CAPTURE WORKSPACE OOM"), "allocate body must contain the capture-workspace branch");
        assertEquals0(count(body, Pattern.compile("\\bresolveCaptureStream\\s*\\(")),
                "B1 resolveCaptureStream( must not be called inside CudaMemoryPool::allocate");
    }

    @Test
    void liveSiblingsRemain() throws Exception {
        Map<Path, String> s = sources();
        String pool = sourceOf(s, POOL_CU);
        String allocateBody = functionBody(pool, ALLOCATE_SIGNATURE);
        Pattern call = Pattern.compile("\\bresolveCaptureStream\\s*\\(");
        // The helper definition plus its three live uses on the free paths (host deferred free, freeStream, STREAM_ROUTE diag).
        int outsideAllocate = count(pool, call) - count(allocateBody, call);
        assertTrue(outsideAllocate >= 4,
                "P1 resolveCaptureStream must keep its definition and the 3 free-path uses; found " + outsideAllocate);
        present(s, "P2", POOL_CU, "\\bCudaMemoryPool::allocateDirect\\s*\\(");
        present(s, "P3", POOL_CU, "\\bensureDirectAllocStream\\s*\\(");
        present(s, "P4", POOL_CU, "\\bisInCaptureWorkspace\\s*\\(");
        present(s, "P5", POOL_H, "\\bvoid\\*\\s+allocateDirect\\s*\\(");
        present(s, "P6", POOL_H, "\\bdirectAllocStreams_\\b");
    }

    private static void assertEquals0(int actual, String message) {
        assertTrue(actual == 0, message + "; found " + actual);
    }
}
