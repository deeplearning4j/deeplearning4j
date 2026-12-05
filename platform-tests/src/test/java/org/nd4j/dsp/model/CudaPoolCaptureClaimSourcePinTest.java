/*
 * Copyright (c) Eclipse Deeplearning4j
 * SPDX-License-Identifier: Apache-2.0
 */
package org.nd4j.dsp.model;

import org.junit.jupiter.api.Test;

import java.nio.file.Files;
import java.nio.file.Path;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Source pins for the capture-claim protocol of CudaMemoryPool (INC-d7726c13d4fd). They state what a RED/GREEN run cannot: that the
 * claimer's wait has no deadline, that a claim from inside a pool host sync is refused before it can wait, and that every pool
 * host sync of a reclaimable stream goes through the one admission.
 */
class CudaPoolCaptureClaimSourcePinTest {

    private static String pool() throws Exception {
        Path root = Path.of("").toAbsolutePath();
        while (root != null && !Files.isDirectory(root.resolve("libnd4j"))) root = root.getParent();
        if (root == null) throw new IllegalStateException("libnd4j source root not found");
        return CppSourceText.stripCommentsAndLiterals(Files.readString(root.resolve("libnd4j/include/memory/cuda/CudaMemoryPool.cu")));
    }

    /** Ruling F(c): no deadline, no timeout fallback anywhere in the pool's claim protocol. */
    @Test
    void theClaimProtocolHasNoDeadline() throws Exception {
        String code = pool();
        Matcher timed = Pattern.compile("\\b(?:wait_for|wait_until|timed_mutex|try_lock_for|try_lock_until|sleep_for|sleep_until)\\b").matcher(code);
        boolean found = timed.find();
        assertFalse(found, found ? "a timed wait in CudaMemoryPool.cu: " + timed.group() : "");
        assertEquals(1, Pattern.compile("\\bdrained\\.wait\\(").matcher(code).results().count(),
                "exactly one wait on the in-flight count, in claimCaptureStream");
    }

    /** Ruling F(c): the claim refuses before it can wait when the calling thread holds an admission. */
    @Test
    void aClaimFromInsideAPoolSyncIsRefusedBeforeItCanWait() throws Exception {
        String body = CppSourceText.functionBody(pool(), "void CudaMemoryPool::claimCaptureStream(");
        int refusal = body.indexOf("StreamSyncAdmission::heldByThisThread()");
        int wait = body.indexOf("drained.wait(");
        int insert = body.indexOf("claims[key]++");
        assertTrue(refusal >= 0, "claimCaptureStream checks the calling thread's admissions");
        assertTrue(wait >= 0, "the wait is in claimCaptureStream");
        assertTrue(refusal < insert && insert < wait, "order: refusal, claim insertion, wait");
        assertTrue(body.substring(refusal, insert).contains("THROW_EXCEPTION("), "the refusal fails closed (throws), it never waits");
    }

    /** The admission is RAII: a leaked in-flight count would make every later claim wait forever (there is no deadline). */
    @Test
    void theAdmissionIsReleasedOnEveryPath() throws Exception {
        String code = pool();
        assertFalse(code.contains("admitStreamSync("), "the hand-written admit/finish pair is gone");
        assertFalse(code.contains("finishStreamSync("), "the hand-written admit/finish pair is gone");
        assertTrue(code.contains("~StreamSyncAdmission()"), "the in-flight mark is dropped in a destructor");
    }

    /** Every host sync of a reclaimable stream is one admitted sync; only the pool's never-captured direct stream is synced bare. */
    @Test
    void everyReclaimableStreamSyncGoesThroughTheAdmission() throws Exception {
        String code = pool();
        Matcher syncs = Pattern.compile("\\bcudaStreamSynchronize\\(").matcher(code);
        int total = 0;
        while (syncs.find()) total++;
        // 1 in syncStreamAdmitted + the pool's own direct-allocation-stream syncs (allocateDirect materialize, releaseAll).
        // The capture-constant arena (two more) was retired in INC-30effbd0a500.
        assertEquals(3, total, "unexpected cudaStreamSynchronize call sites in CudaMemoryPool.cu");
        assertTrue(CppSourceText.functionBody(code, "StreamSyncOutcome syncStreamAdmitted(").contains("cudaStreamSynchronize("),
                "the reclaim sync lives in syncStreamAdmitted");
    }
}
