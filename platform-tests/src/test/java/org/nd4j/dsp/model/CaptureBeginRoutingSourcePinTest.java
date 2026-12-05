/*
 * Copyright (c) Eclipse Deeplearning4j
 * SPDX-License-Identifier: Apache-2.0
 */
package org.nd4j.dsp.model;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.Set;
import java.util.regex.Matcher;
import java.util.regex.Pattern;
import java.util.stream.Collectors;
import java.util.stream.Stream;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.nd4j.common.tests.tags.TagNames;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Source pins for ruling F(b) of INC-d7726c13d4fd: every CUDA/HIP stream-capture BEGIN goes through CaptureStateGuard, because the guard's single
 * begin function claims the stream in the memory pool (claimCaptureStream) BEFORE the real begin, and nothing that begins a capture elsewhere can
 * be seen by the pool's reclaim. The allowlist is the guard's own translation units: nothing else may contain the token.
 *
 * <p>The scan strips comments and string/char literals first (the tree has many comments that name the call), and covers the runtime, driver and
 * HIP spellings: {@code cudaStreamBeginCapture}, {@code cudaStreamBeginCaptureToGraph}, {@code cuStreamBeginCapture}, {@code hipStreamBeginCapture}.
 * Limit: the stripper does not understand C++ digit separators or raw string literals; a file that uses one can hide a token after it (one file in
 * libnd4j/include matches a digit-separator-like pattern, execution/vulkan/VulkanExecutionStream.cpp, which has no capture call).
 *
 * <p>The routed begins: CudaGraphHandle::beginCapture (the funnel of every DSP capture), CudaGraphScheduler::beginCapture,
 * LaunchContext::beginGraphCapture, NativeOps_transfer.cu (runInStreamCapture and the pool capture hold), NativeOps_dsp.cu (captureCopy and
 * dbCaptureAndReplay). Each releases its claim after the end (or in its abort path).
 */
@Tag(TagNames.BACKEND_FREE)
class CaptureBeginRoutingSourcePinTest {
    /** The guard's own translation units (graph/CaptureStateGuard.h, plus graph/impl/CaptureStateGuard.cu when the unit adds one). */
    private static final Set<String> GUARD_UNITS = Set.of(
            "libnd4j/include/graph/CaptureStateGuard.h",
            "libnd4j/include/graph/impl/CaptureStateGuard.cu");
    private static final Pattern RAW_BEGIN =
            Pattern.compile("\\b(?:cuda|cu|hip)StreamBeginCapture(?:ToGraph)?\\b");
    private static final Pattern SOURCE_FILE = Pattern.compile(".*\\.(?:h|hpp|hh|cuh|cu|c|cc|cpp|cxx|inl)$");

    private static Path root() {
        Path root = Path.of("").toAbsolutePath();
        while (root != null && !Files.isDirectory(root.resolve("libnd4j"))) root = root.getParent();
        if (root == null) throw new IllegalStateException("libnd4j source root not found");
        return root;
    }

    private static List<Path> sources() throws IOException {
        try (Stream<Path> files = Files.walk(root().resolve("libnd4j/include"))) {
            return files.filter(Files::isRegularFile)
                    .filter(p -> SOURCE_FILE.matcher(p.getFileName().toString()).matches())
                    .sorted()
                    .collect(Collectors.toList());
        }
    }

    private static String relative(Path file) {
        return root().relativize(file).toString().replace('\\', '/');
    }

    @Test
    void noStreamCaptureBeginOutsideTheGuard() throws Exception {
        List<String> offenders = new ArrayList<>();
        for (Path file : sources()) {
            String relative = relative(file);
            if (GUARD_UNITS.contains(relative)) continue;
            String code = CppSourceText.stripCommentsAndLiterals(Files.readString(file));
            String[] lines = code.split("\n", -1);
            for (int i = 0; i < lines.length; i++) {
                if (RAW_BEGIN.matcher(lines[i]).find()) offenders.add(relative + ":" + (i + 1) + ": " + lines[i].trim());
            }
        }
        assertTrue(offenders.isEmpty(),
                "stream capture begins outside CaptureStateGuard (each must call the guard's begin, which claims the stream in the pool first):\n"
                        + String.join("\n", offenders));
    }

    @Test
    void theGuardHasExactlyOneRealBeginAndClaimsBeforeIt() throws Exception {
        List<String> guardSources = new ArrayList<>();
        for (String unit : GUARD_UNITS) {
            Path file = root().resolve(unit);
            if (Files.isRegularFile(file)) guardSources.add(CppSourceText.stripCommentsAndLiterals(Files.readString(file)));
        }
        assertFalse(guardSources.isEmpty(), "the capture guard's translation units do not exist");
        int begins = 0;
        for (String code : guardSources) {
            Matcher matcher = RAW_BEGIN.matcher(code);
            while (matcher.find()) {
                begins++;
                int functionStart = code.lastIndexOf("beginStreamCapture(", matcher.start());
                assertTrue(functionStart >= 0, "the guard's real begin must live in beginStreamCapture");
                String beforeBegin = code.substring(functionStart, matcher.start());
                assertTrue(beforeBegin.contains("claimCaptureStream("),
                        "beginStreamCapture must claim the stream in the pool BEFORE the real begin");
            }
        }
        assertEquals(1, begins, "the guard has exactly one real capture begin (no alternative begin path)");
    }
}
