/*
 * Copyright (c) Eclipse Deeplearning4j
 * SPDX-License-Identifier: Apache-2.0
 */
package org.nd4j.dsp.model;

import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.nd4j.common.tests.tags.TagNames;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Source pins for INC-931a19d023c4 (MmulHelper direction 1: one flag, one meaning).
 *
 * <p>{@code tl_cublasGapStreamReady} means "the cuBLAS handle's stream and workspace are configured for this DSP gap
 * loop" (introduced for that purpose; set at NativeDynamicShapePlan_gpubackend.cu:2723). It does not prove the operands
 * are device-current, so it must never skip the prepareSpecialUse / registerSpecialUse coherence brackets. Its only
 * legitimate readers are the stream/workspace setup sites: MmulHelper.cu's two {@code !tl_cublasGapStreamReady &&
 * !DebugHelper::inCaptureRegion() && DebugHelper::currentCaptureStream() == nullptr} blocks and NativeDynamicShapePlan_batchgemm.cu's
 * {@code !tl_cublasGapStreamReady && !tl_graphExecutionActive} block. The persistent cast cache does not need the flag
 * either: every MmulHelper call in a composite-replay gap runs under DspReplayGuard (tl_dspReplayActive), which
 * matmulUsesCastCache already reads.
 *
 * <p>Fails on the old code: 11 bracket lines read {@code if (!tl_cublasGapStreamReady) NDArray::prepare/registerSpecialUse}
 * and matmulUsesCastCache reads the flag.
 */
@Tag(TagNames.BACKEND_FREE)
class MmulHelperGapFlagContractTest {
    private static final String FLAG = "tl_cublasGapStreamReady";
    private static final String STREAM_SETUP_GUARD =
            "if (!tl_cublasGapStreamReady && !DebugHelper::inCaptureRegion() && DebugHelper::currentCaptureStream() == nullptr) {";

    private static String source(String relative) throws Exception {
        Path root = Path.of("").toAbsolutePath();
        while (root != null && !Files.isDirectory(root.resolve("libnd4j"))) root = root.getParent();
        if (root == null) throw new IllegalStateException("libnd4j source root not found");
        return Files.readString(root.resolve(relative));
    }

    private static String mmulHelper() throws Exception {
        return source("libnd4j/include/helpers/cuda/MmulHelper.cu");
    }

    @Test
    void gapFlagNeverGuardsACoherenceBracket() throws Exception {
        List<String> offending = new ArrayList<>();
        String[] lines = mmulHelper().split("\n", -1);
        for (int i = 0; i < lines.length; i++) {
            String line = lines[i];
            if (line.contains(FLAG) && (line.contains("prepareSpecialUse") || line.contains("registerSpecialUse")))
                offending.add("MmulHelper.cu:" + (i + 1) + ": " + line.trim());
        }
        assertTrue(offending.isEmpty(), "the gap-loop stream flag skips coherence brackets:\n" + String.join("\n", offending));
    }

    @Test
    void gapFlagIsReadOnlyAtTheStreamAndWorkspaceSetupSites() throws Exception {
        List<String> readers = new ArrayList<>();
        String[] lines = mmulHelper().split("\n", -1);
        for (int i = 0; i < lines.length; i++) {
            String line = lines[i];
            if (!line.contains(FLAG)) continue;
            String trimmed = line.trim();
            if (trimmed.startsWith("//")) {
                readers.add("MmulHelper.cu:" + (i + 1) + " (comment): " + trimmed);
                continue;
            }
            if (trimmed.startsWith("extern ")) continue;
            if (trimmed.equals(STREAM_SETUP_GUARD)) continue;
            readers.add("MmulHelper.cu:" + (i + 1) + ": " + trimmed);
        }
        assertTrue(readers.isEmpty(), "unexpected readers of " + FLAG + ":\n" + String.join("\n", readers));

        long setupSites = mmulHelper().lines().map(String::trim).filter(STREAM_SETUP_GUARD::equals).count();
        assertEquals(2, setupSites, "MmulHelper keeps exactly the two stream/workspace setup reads of " + FLAG);

        String batchGemm = source("libnd4j/include/graph/impl/NativeDynamicShapePlan_batchgemm.cu");
        assertTrue(batchGemm.contains("if (!tl_cublasGapStreamReady && !tl_graphExecutionActive) {"),
                "the batched-GEMM stream/workspace setup read stays");
    }

    @Test
    void castCacheDoesNotReadTheGapFlag() throws Exception {
        String source = mmulHelper();
        int start = source.indexOf("static bool matmulUsesCastCache()");
        assertTrue(start >= 0, "matmulUsesCastCache exists");
        int end = source.indexOf('}', start);
        String body = source.substring(start, end);
        assertFalse(body.contains(FLAG), "matmulUsesCastCache reads " + FLAG + ": " + body);
        assertTrue(body.contains("tl_dspReplayActive"), "composite-replay gaps keep the cast cache via tl_dspReplayActive");
    }
}
