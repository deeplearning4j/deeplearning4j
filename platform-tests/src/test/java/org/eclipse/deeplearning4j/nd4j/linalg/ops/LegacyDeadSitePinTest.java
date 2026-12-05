/*
 * Copyright (c) Eclipse Deeplearning4j
 * SPDX-License-Identifier: Apache-2.0
 */
package org.eclipse.deeplearning4j.nd4j.linalg.ops;

import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.nd4j.common.tests.tags.TagNames;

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
 * Source pins for the deleted DEAD legacy launch sites (INC-931a19d023c4 SLOT 8 (i)): the TAD execScalarInt path,
 * every inverse broadcast family (plain / bool / int), the TAD and with-dims integer broadcast, and the
 * embedLookupMultiToken kernel. None had a caller on any backend.
 *
 * <p>Fails on the old code: every ABSENT pattern matches the pre-deletion tree (the failure message lists the files).
 * The PRESENT patterns are the live siblings that share kernels, macros and adapters with the deleted code; they catch
 * an over-eager deletion.
 */
@Tag(TagNames.BACKEND_FREE)
class LegacyDeadSitePinTest {
    private static final Pattern SOURCE = Pattern.compile(".*\\.(h|hpp|hXX|chpp|cpp|cu|cuh|in|cmake|cxx)$");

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

    @Test
    void deadLegacyLaunchSitesAreGone() throws Exception {
        Map<Path, String> s = sources();
        absent(s, "A1", null, "\\bexecInverseBroadcast(Bool|Int)?\\b");
        absent(s, "A2", null, "\\bintermediateInverseBroadcast\\b");
        absent(s, "A3", null, "\\btransformInverseCuda\\b");
        absent(s, "A4", null, "\\bexecInverse\\b");
        absent(s, "A5", null, "\\bbroadcast(Bool|Int)?InverseSimple(Cached)?\\b");
        absent(s, "A6", null, "embedLookupMultiToken");
        absent(s, "A7", null, "scalar_tad_ints");
        assertFalse(Files.exists(root().resolve("libnd4j/include/legacy/cpu/NativeOpExecutioner_scalar_tad_ints.cpp")),
                "A7 the CPU TAD execScalarInt file is deleted");
        // Overload-specific: the live simple execScalarInt / execBroadcastInt take no dimensionLength.
        absent(s, "A8", null, "(?s)\\bexecScalarInt\\s*\\([^;{}]*\\bdimensionLength\\b");
        absent(s, "A9", null, "(?s)\\bexecBroadcastInt\\s*\\([^;{}]*\\bdimensionLength\\b");
        absent(s, "A10", null, "SD_LEGACY_SCALAR\\(execScalarInt\\)");
        absent(s, "A11", null, "SD_VULKAN_SCALAR\\(execScalarInt\\s*,");
        absent(s, "A12", null, "SD_LEGACY_BROADCAST\\(execBroadcastInt\\)");
        absent(s, "A13", null, "SD_VULKAN_BROADCAST\\(execBroadcastInt\\s*,");
        absent(s, "A14a", "include/loops/cuda/scalar_int.cu", "AlongDimension");
        absent(s, "A14b", "include/loops/scalar_int.h", "AlongDimension");
        absent(s, "A15", "cmake/TemplateProcessing.cmake", "ScalarIntTransform<[^>]*>::executeCudaAlongDimension");
        absent(s, "A16", "include/loops/cpu/scalar_int.cpp", "(?s)transform\\s*\\([^;{}]*\\bdimensionLength\\b");
        // The CPU with-dims BroadcastInt::exec was called only by the deleted TAD execBroadcastInt (O1-O6).
        absent(s, "A17a", null, "(?s)BroadcastInt<[^>]*>::exec\\([^;{}]*\\bdimensionLength\\b");
        absent(s, "A17b", "include/loops/broadcasting_int.h", "(?s)static void exec\\(int opNum[^;{}]*\\bdimensionLength\\b");
    }

    @Test
    void liveSiblingsRemain() throws Exception {
        Map<Path, String> s = sources();
        present(s, "P1", "include/loops/cuda/broadcasting_int.cu", "\\bbroadcastIntSimpleCached\\b");
        present(s, "P2", "include/legacy/NativeOpExecutioner.h", "SD_LEGACY_SCALAR_SIMPLE\\(execScalarInt\\)");
        present(s, "P3a", "include/legacy/NativeOpExecutioner.h", "SD_LEGACY_SCALAR\\(execScalar\\)");
        present(s, "P3b", "include/legacy/NativeOpExecutioner.h", "SD_LEGACY_SCALAR\\(execScalarBool\\)");
        present(s, "P4", "include/legacy/vulkan/NativeOpExecutioner_scalar.cpp", "SD_VULKAN_SCALAR_SIMPLE\\(execScalarInt\\s*,");
        present(s, "P5", "include/legacy/vulkan/NativeOpExecutioner_broadcast.cpp", "SD_VULKAN_BROADCAST_SIMPLE\\(execBroadcastInt");
        present(s, "P6a", "include/legacy/NativeOpExecutioner.h", "SD_LEGACY_BROADCAST\\(execBroadcast\\)");
        present(s, "P6b", "include/legacy/NativeOpExecutioner.h", "SD_LEGACY_BROADCAST_BOOL\\(execBroadcastBool\\)");
        present(s, "P6c", "include/legacy/NativeOpExecutioner.h", "SD_LEGACY_BROADCAST_SIMPLE\\(execBroadcastInt\\)");
        // The Vulkan inverse B-arg contract stays this save (always false at every caller).
        present(s, "P7a", "include/legacy/vulkan/NativeOpExecutioner_broadcast.cpp", "bool\\s+inverse");
        present(s, "P7b", "include/legacy/vulkan/NativeOpExecutioner_broadcast.cpp", "booleanArguments\\.emplace_back\\(inverse\\)");
        present(s, "P8", "include/legacy/cpu/NativeOpExecutioner_integer.cpp", "\\bexecBroadcastInt\\s*\\(");
        present(s, "P9", "include/loops/cpu/broadcasting_int.hpp", "BroadcastInt<[^>]*>::exec\\(");
    }
}
