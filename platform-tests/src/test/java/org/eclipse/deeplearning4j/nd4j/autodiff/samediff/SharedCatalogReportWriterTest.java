/*
 * Copyright (c) Eclipse Deeplearning4j
 * SPDX-License-Identifier: Apache-2.0
 */
package org.eclipse.deeplearning4j.nd4j.autodiff.samediff;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.List;
import java.util.Map;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.nd4j.common.config.ND4JSystemProperties;
import org.nd4j.common.tests.tags.TagNames;

import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * Writes the batch-shared catalog report (ADR-0202 Decision 6, {@link SharedCatalogReport}). run_test_batch.sh runs
 * it as its own stage, so it is a fresh JVM whose only native calls render the sections
 * {@link ND4JSystemProperties#KERNELSPEC_SHARED_REPORT_SECTIONS} names (the union of what the batch's consumer classes
 * read: {@code full}, {@code export}, {@code consistency}, {@code coverage}, {@code reference},
 * {@code runtime_agreement}, {@code census}, {@code inventory}; the whole catalog report only when a consumer scans
 * every section).
 * Nothing changed routing, helpers, device profiles or dispatch state before it, so the sections are the ones every
 * consumer JVM would render under the batch's defaults. The census follows the coverage section in one JVM, so the
 * sweep runs once: both read the same fingerprinted native cell cache.
 * A batch writes it exactly once; an existing file is refused, never overwritten. In a --gate batch with no user
 * define the gate's JVM writes it instead (KernelSpecCatalogConsistencyTest) and this stage does not run.
 *
 * <p>It writes through {@link SharedCatalogReport#writeWitnessed}, the batch's one fresh==shared witness: every
 * section is read back through the readers' verification and must equal what this JVM rendered, and when the whole
 * report is written, ScopedCoverageReportWitnessTest's two witnesses that need it rendered in their own process run
 * here (the catalog sections, rendered alone before the whole report, are its slices and a second render reproduces
 * it; this process's observed evidence is its COVERAGE_OBSERVED lines). The consumers then compare their own fresh,
 * scoped renders against the file in another JVM, so no consumer class re-runs a whole sweep.
 */
@Tag(TagNames.FULL_CI)
@Tag("dsp")
public class SharedCatalogReportWriterTest {

    @Test
    public void writeSharedCatalogReport() throws IOException {
        final String path = SharedCatalogReport.sharedReportFile();
        assumeTrue(!path.isEmpty(), "only run_test_batch.sh's shared-report stage sets "
                + ND4JSystemProperties.KERNELSPEC_SHARED_REPORT_FILE + "; there is nothing to write without it");
        final List<String> sections = SharedCatalogReport.sectionsToWrite();
        assertFalse(sections.isEmpty(), ND4JSystemProperties.KERNELSPEC_SHARED_REPORT_FILE + " is set but "
                + ND4JSystemProperties.KERNELSPEC_SHARED_REPORT_SECTIONS + " names no section to write");
        final Path target = Paths.get(path);
        assertFalse(Files.exists(target), target + " exists: a batch writes its shared catalog report once");
        // The sections alone first, so each computes its own cells before the whole report's sweep fills the cache.
        final List<String> catalogSections = sections.contains(SharedCatalogReport.FULL)
                ? ScopedCoverageReportWitnessTest.renderCatalogSections() : null;
        final Map<String, String> rendered = SharedCatalogReport.writeWitnessed(target, sections, catalogSections);
        assertTrue(Files.size(target) > 0, target + " is empty after the write");
        System.out.println("SHARED_CATALOG_REPORT_WRITTEN " + target.toAbsolutePath() + " sections="
                + String.join(",", rendered.keySet()) + " bytes=" + Files.size(target));
    }
}
