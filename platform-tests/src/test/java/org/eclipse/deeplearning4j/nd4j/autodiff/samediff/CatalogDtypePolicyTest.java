/*
 * Copyright (c) Eclipse Deeplearning4j
 * SPDX-License-Identifier: Apache-2.0
 */
package org.eclipse.deeplearning4j.nd4j.autodiff.samediff;

import java.util.ArrayList;
import java.util.List;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.nativeblas.NativeOps;

import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assertions.fail;

/**
 * Catalog dtype/accumulator policy report (libnd4j graph/kernelspec/NativeTypePolicy.h):
 * parses {@link NativeOps#kernelSpecDtypePolicyReport()} and fails, listing
 * every divergence in one run, when a REDUCTION row's registered signature
 * resolves a native accumulator that disagrees with the catalog's own
 * declared accumulator (NATIVE_ACC != CATALOG_ACC). A row the report could
 * not resolve (UNDERIVABLE) is not a divergence by itself -- it is surfaced
 * separately so the coordinator can see what this phase could not yet
 * decide, without failing the gate on an open question.
 *
 * <p>Admission is not this report's concern: a row's admitted dtype mask is
 * always derived from the op's own native DECLARE_TYPES
 * (effectiveKernelSpecDtypes()/kernelCoverageNativeDtypeMask(),
 * .kompile/memory/dtype_single_source_design.md) and can no longer drift, so
 * there is nothing left for a per-row dtype-admission check to catch here.
 *
 * <p>This is a reporting gate only: it does not change any KernelSpecOpTable.cpp
 * row and is independent of {@code crossCheckKernelSpecCatalog()}'s own blocking
 * issue count (kernelSpecCatalogIssueCount()).
 */
@Tag("dsp")
public class CatalogDtypePolicyTest {

    @Test
    void dtypePolicyMatchesNativeForEveryRow() {
        NativeOps nativeOps = Nd4j.getNativeOps();
        String report = nativeOps.kernelSpecDtypePolicyReport();
        assertTrue(report != null && !report.isEmpty(), "kernelSpecDtypePolicyReport() returned an empty report");

        List<String> accMismatches = new ArrayList<>();
        List<String> unresolved = new ArrayList<>();

        for (String line : report.split("\n")) {
            if (line.isEmpty()) continue;
            String[] tokens = line.split("\\s+");
            if (tokens.length == 0) continue;

            if (tokens[0].equals("ACC_POLICY")) {
                int underivableIndex = -1;
                for (int i = 2; i < tokens.length; i++) {
                    if (tokens[i].equals("UNDERIVABLE")) {
                        underivableIndex = i;
                        break;
                    }
                }
                if (underivableIndex >= 0) {
                    unresolved.add(line);
                    continue;
                }
                // ACC_POLICY <row> <dtype> NATIVE_ACC <type> CATALOG_ACC <type>
                if (tokens.length < 7) {
                    unresolved.add(line);
                    continue;
                }
                String row = tokens[1];
                String dtype = tokens[2];
                String nativeAcc = tokens[4];
                String catalogAcc = tokens[6];
                if (!nativeAcc.equals(catalogAcc)) {
                    accMismatches.add(row + " " + dtype + ": NATIVE_ACC " + nativeAcc + " != CATALOG_ACC "
                            + catalogAcc + " -- " + line);
                }
            }
        }

        StringBuilder message = new StringBuilder();
        if (!accMismatches.isEmpty()) {
            message.append(accMismatches.size()).append(" ACC_POLICY mismatch(es):\n");
            for (String m : accMismatches) message.append("  ").append(m).append('\n');
        }
        if (!unresolved.isEmpty()) {
            message.append(unresolved.size())
                    .append(" row(s)/dtype(s) this phase could not resolve (UNDERIVABLE, not a divergence):\n");
            for (String u : unresolved) message.append("  ").append(u).append('\n');
        }

        if (!accMismatches.isEmpty()) {
            fail(message.toString());
        }
    }
}
