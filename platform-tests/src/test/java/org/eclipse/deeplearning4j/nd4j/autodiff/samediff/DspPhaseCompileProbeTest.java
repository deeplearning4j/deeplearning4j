/*
 * Copyright (c) Eclipse Deeplearning4j
 * SPDX-License-Identifier: Apache-2.0
 */
package org.eclipse.deeplearning4j.nd4j.autodiff.samediff;

import java.nio.file.Files;
import java.nio.file.Path;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.nd4j.common.tests.tags.TagNames;
import static org.junit.jupiter.api.Assertions.*;

/** Source boundary guards; CUDA numerical coverage is run separately with VERIFY/full. */
@Tag("source-lint")
@Tag(TagNames.BACKEND_FREE)
class DspPhaseCompileProbeTest {
    private String source(String name) throws Exception {
        return Files.readString(Path.of("..").toAbsolutePath().normalize().resolve(
                "libnd4j/include/graph/impl/" + name));
    }

    @Test
    void observationsBracketCompileBeforeCaptureCleanup() throws Exception {
        String source = source("NativeDynamicShapePlan.cpp");
        int before = source.indexOf("\"before-phaseCompile\"");
        int compile = source.indexOf("phaseCompile(externalInputs, numExternalInputs);", before);
        int after = source.indexOf("\"after-phaseCompile\"", compile);
        int cleanup = source.indexOf("dspEndStaleCapture", after);
        assertTrue(before >= 0 && compile > before && after > compile && cleanup > after);
        String boundary = source.substring(source.lastIndexOf("#ifdef SD_CUDA", before), after);
        assertEquals(2, boundary.split("probePhaseCompileOutputs\\(", -1).length - 1);
        assertEquals(2, boundary.split("requestedOutputs, requestedOutputSlotIndices_", -1).length - 1);
    }

    @Test
    void temporalProbeRequiresAnExplicitSlotAndBracketsItsExecution() throws Exception {
        String source = source("NativeDynamicShapePlan_segments.cpp");
        int before = source.indexOf("\"before-warmup-op-\"");
        int execute = source.indexOf("status = executeCpuSlotWithFastPaths(stepIdx);", before);
        int after = source.indexOf("\"after-warmup-op-\"", execute);
        assertTrue(before >= 0 && execute > before && after > execute);
        assertTrue(source.contains("return executeSlot(targetSlotIdx, externalArrays, numExt, stream);"));
        String inputProbe = source.substring(source.lastIndexOf("#ifdef SD_CUDA", before), execute);
        String outputProbe = source.substring(source.lastIndexOf("#ifdef SD_CUDA", after), after);
        for (String probe : new String[]{inputProbe, outputProbe}) {
            assertTrue(probe.contains("numericDiagnostics.traceSlot() == stepIdx"));
            assertTrue(probe.contains("executeCount_ == 0 && !streamIsCapturing"));
            assertTrue(probe.contains("numericDiagnostics.getEnabledMask() & DSP_DIAG_VERIFY"));
            assertTrue(probe.contains("numericDiagnostics.getLevel() == DSP_LEVEL_FULL"));
        }
    }

    @Test
    void probeUsesOwnedDeviceSnapshotAndCaptureSafeExplicitOptIn() throws Exception {
        String source = source("NativeDynamicShapePlan_cuda.cu");
        int start = source.indexOf("void summarizePhaseCompileOutput(");
        int end = source.indexOf("void NativeDynamicShapePlan::platformDumpLogitsArgmax", start);
        assertTrue(start >= 0 && end > start);
        String probe = source.substring(start, end);
        assertTrue(probe.contains("std::vector<T> snapshot"));
        assertTrue(probe.contains("static_cast<const T*>(db->special()) + lo"));
        assertTrue(probe.contains("snapshot[arr->getOffset(i) - lo]"));
        // The snapshot is copied on the storage's owning device (a sharded segment's storage is not
        // readable from the plan's primary-device copyStream); host/managed storage keeps copyStream.
        assertTrue(probe.contains("const cudaStream_t stream = ownerDevice >= 0 ? cudaStreamPerThread : copyStream;"));
        assertTrue(probe.contains("cudaMemcpyDefault, stream);"));
        assertTrue(probe.contains("cudaStreamSynchronize(stream)"));
        assertTrue(probe.indexOf("if (switchDevice) cudaSetDevice(ownerDevice);")
                < probe.indexOf("if (switchDevice) cudaSetDevice(callerDevice);"), "Restore the caller's device");
        assertFalse(probe.contains("->syncToHost("));
        assertFalse(probe.contains("->primary("));
        assertFalse(probe.contains("->e<"));
        int entry = probe.indexOf("void probePhaseCompileOutputs(");
        String driver = probe.substring(entry);
        assertTrue(driver.indexOf("getEnabledMask() & DSP_DIAG_VERIFY") < driver.indexOf("std::vector<cudaStream_t>"));
        assertTrue(driver.contains("getLevel() != DSP_LEVEL_FULL) return;"));
        assertTrue(driver.indexOf("cudaStreamIsCapturing(candidate, &status)") < driver.indexOf("cudaStreamSynchronize(candidate)"));
        assertTrue(driver.contains("DebugHelper::currentCaptureStream()"));
        assertTrue(driver.contains("DebugHelper::streamIsBeingCaptured(&tlsCaptureCandidate)"));
        assertFalse(driver.contains("inGraphCapture("));
        assertFalse(driver.contains("cudaGetLastError("));
        assertFalse(driver.contains("dspEndStaleCapture("));
        assertTrue(driver.contains("SD_FLOAT_TYPES"));
    }
}
