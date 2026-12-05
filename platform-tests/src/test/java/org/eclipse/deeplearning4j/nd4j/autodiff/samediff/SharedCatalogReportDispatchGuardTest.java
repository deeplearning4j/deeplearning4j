/*
 * Copyright (c) Eclipse Deeplearning4j
 * SPDX-License-Identifier: Apache-2.0
 */
package org.eclipse.deeplearning4j.nd4j.autodiff.samediff;

import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.Collections;
import java.util.List;
import org.bytedeco.javacpp.Loader;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import org.junit.jupiter.api.parallel.Isolated;
import org.nd4j.common.config.ND4JSystemProperties;
import org.nd4j.linalg.factory.Environment;
import org.nd4j.linalg.factory.Nd4j;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * ADR-0202 Decision 6: a batch-shared catalog report is read only under the dispatch state its writer rendered under.
 * The writer records its {@code kernelSpecCoverageFingerprint()}; every read compares this JVM's current one and throws
 * on a difference, naming the differing input, and reads again once the state is restored. The host BLAS facts the
 * inventory's NATIVE_CONTRACTION_ORDER reads are part of that state. The artifact fingerprint is jar content, never a
 * path JavaCPP's shared cache resolves. The inventory section needs no coverage sweep, so this costs seconds.
 */
@Tag("dsp")
@Isolated("Sets the shared catalog report property and flips the process-wide allowHelpers and enableBlas switches")
class SharedCatalogReportDispatchGuardTest {

    @TempDir
    Path directory;

    @Test
    void aReadUnderAnotherDispatchStateThrowsAndTheRestoredStateReadsAgain() throws IOException {
        assertTrue(SharedCatalogReport.sharedReportFile().isEmpty(),
                "this class is no shared-report consumer, so its fork must not carry the property");
        Path report = directory.resolve("shared-catalog-report.txt");
        SharedCatalogReport.write(report, Collections.singletonList(SharedCatalogReport.INVENTORY));
        String written = new String(Files.readAllBytes(report), StandardCharsets.UTF_8);
        assertTrue(written.startsWith(SharedCatalogReport.HEADER), written.substring(0, Math.min(200, written.length())));
        assertTrue(written.contains("\n#dispatch "), "the writer must record its dispatch state");

        Environment env = Nd4j.getEnvironment();
        boolean previous = env.helpersAllowed();
        System.setProperty(ND4JSystemProperties.KERNELSPEC_SHARED_REPORT_FILE, report.toString());
        try {
            String inventory = SharedCatalogReport.catalogSectionReport(SharedCatalogReport.INVENTORY);
            assertFalse(inventory.isEmpty());

            env.allowHelpers(!previous);
            IllegalStateException refused = assertThrows(IllegalStateException.class,
                    () -> SharedCatalogReport.catalogSectionReport(SharedCatalogReport.INVENTORY),
                    "allowHelpers is a dispatch-epoch input, so a read after flipping it must be refused");
            assertTrue(refused.getMessage().contains("HELPER_CONFIG"), refused.getMessage());

            env.allowHelpers(previous);
            assertEquals(inventory, SharedCatalogReport.catalogSectionReport(SharedCatalogReport.INVENTORY),
                    "the fingerprint hashes values: the restored state must read the file again");

            boolean blas = env.isEnableBlas();
            env.setEnableBlas(!blas);
            try {
                IllegalStateException blasRefused = assertThrows(IllegalStateException.class,
                        () -> SharedCatalogReport.catalogSectionReport(SharedCatalogReport.INVENTORY),
                        "enableBlas decides NATIVE_CONTRACTION_ORDER, so a read after flipping it must be refused");
                assertTrue(blasRefused.getMessage().contains("hostBlas enableBlas=" + (blas ? 1 : 0)),
                        blasRefused.getMessage());
            } finally {
                env.setEnableBlas(blas);
            }
            assertEquals(inventory, SharedCatalogReport.catalogSectionReport(SharedCatalogReport.INVENTORY),
                    "restoring enableBlas must read the file again");
        } finally {
            env.allowHelpers(previous);
            System.clearProperty(ND4JSystemProperties.KERNELSPEC_SHARED_REPORT_FILE);
        }
    }

    @Test
    void theArtifactFingerprintIsJarContentNeverAJavaCppCachePath() throws IOException {
        assertNotEquals("", System.getProperty(ND4JSystemProperties.JAVACPP_PATHS_FIRST),
                "JavaCPP reads an empty pathsFirst as true: platform-tests forwards false, or an explicit opt-in");
        String cache = Loader.getCacheDir().toPath().toString();
        List<String> lines = SharedCatalogReport.fingerprint();
        assertTrue(lines.stream().anyMatch(line -> line.startsWith("native ") && line.contains("!/")),
                "the backend jar's native libraries must be fingerprinted as jar entries: " + lines);
        assertTrue(lines.stream().anyMatch(line -> line.matches("javacpp pathsFirst=[01]")), lines.toString());
        for (String line : lines)
            if (!line.startsWith("loaded"))
                assertFalse(line.contains(cache), "a jar line names JavaCPP's per-JVM cache: " + line);
        // ADR-0202 (b): every library JavaCPP loaded from outside a classpath jar's extraction (a system library, a
        // pathsFirst sideload) is an input by its real file.
        for (String filename : Loader.getLoadedLibraries().values()) {
            if (filename == null) continue;
            Path file = Paths.get(filename);
            if (!file.isAbsolute() || !Files.exists(file)) continue;
            Path real = file.toRealPath();
            if (SharedCatalogReport.extractedFromClasspathJar(real)) continue;
            assertTrue(lines.stream().anyMatch(line -> line.startsWith("loaded ") && line.endsWith(" " + real)),
                    "a library loaded from " + real + " is no fingerprint input: " + lines);
        }
    }
}
