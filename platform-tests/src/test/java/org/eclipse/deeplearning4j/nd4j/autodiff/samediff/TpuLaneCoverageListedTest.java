/*
 * Copyright (c) Eclipse Deeplearning4j
 * SPDX-License-Identifier: Apache-2.0
 */
package org.eclipse.deeplearning4j.nd4j.autodiff.samediff;

import java.util.Map;
import java.util.TreeMap;
import java.util.regex.Matcher;
import java.util.regex.Pattern;
import org.eclipse.deeplearning4j.nd4j.backends.RegisteredBackends;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.nd4j.common.tests.tags.TagNames;
import org.nd4j.linalg.api.ops.contract.KernelSpecContract;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.nativeblas.NativeOps;

import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Every compiled lane an artifact links must appear in that artifact's own lane-coverage table
 * (KernelLaneCoverage.cpp's formatKernelLaneCoverageReport), with real admit/decline cells from the
 * same central emission probe every other lane uses. kEngineStableHlo (graph/tpu/
 * StableHloKernelExprEmitter.cpp) registers through RowDispatch.h's registerLaneTables exactly like
 * Triton/MLX/OneDnnGraph do, but nd4j-tpu's own StableHLO lane needs no PJRT device to be admitted
 * or emitted (admission is MLIR text plus mlir::verify()) -- unlike running an actual TPU segment,
 * this test needs no addressable TPU device, only the nd4j-tpu artifact on the classpath.
 */
@Tag(TagNames.TPU)
public class TpuLaneCoverageListedTest {
    private static final String TPU_BACKEND_CLASS = "org.nd4j.linalg.jtpu.JTpuBackend";
    private static final String MISSING_HINT = "nd4j-tpu is not on the classpath; run from platform-tests with -Ptest-tpu";

    // KernelLaneCoverage.cpp's formatKernelLaneTableReport (the catalog inventory): "COVERAGE_TABLE_LANES a,b,c".
    private static final Pattern TABLE_LANES = Pattern.compile("^COVERAGE_TABLE_LANES (.*)$", Pattern.MULTILINE);

    @Test
    public void stableHloLaneIsListedWithAdmittedCells() {
        // Fails (not skips) off the TPU classpath by design: this class is tag-filtered to the
        // TPU test profile the same way TpuGraphBackendTest/TpuBackendSmokeTest are.
        RegisteredBackends.require(TPU_BACKEND_CLASS, MISSING_HINT);

        NativeOps nativeOps = Nd4j.getNativeOps();
        String report = nativeOps.kernelSpecCatalogInventoryReport();

        Matcher lanesLine = TABLE_LANES.matcher(report);
        assertTrue(lanesLine.find(), "no COVERAGE_TABLE_LANES line in report:\n" + report);
        String[] lanes = lanesLine.group(1).split(",");
        boolean stableHloListed = false;
        for (String lane : lanes) {
            if ("stablehlo".equals(lane)) {
                stableHloListed = true;
                break;
            }
        }
        assertTrue(stableHloListed,
                "nd4j-tpu links graph/tpu/StableHloKernelExprEmitter.cpp (kEngineStableHlo) but "
                        + "COVERAGE_TABLE_LANES omits \"stablehlo\": " + lanesLine.group(1));

        // Admission is the lane's own typed translation: CENTRAL_TYPED_ADMISSION (EMIT in its older spelling)
        // alone. SUPPLY (the native op running as a native region) and NATIVE_DEFERRED are listed cells,
        // never admitted ones.
        // ADR-0202 Decision 6: the batch's shared census when the batch shares one, installed before this class's only
        // coverage read (after the classpath check, so an off-profile run keeps its message). No input is flipped.
        SharedCatalogReport.useSharedCoverageCensus();
        SharedCatalogReport.requireCensusInstalledExactlyWhenShared();
        int admitted = 0;
        Map<String, Integer> verdicts = new TreeMap<>();
        for (KernelSpecContract.CoverageCell cell : KernelSpecContract.laneCoverageCells("stablehlo")) {
            if (!"stablehlo".equals(cell.getEngine())) continue;
            verdicts.merge(cell.getVerdict(), 1, Integer::sum);
            switch (cell.getVerdict()) {
                case "CENTRAL_TYPED_ADMISSION":
                case "EMIT":
                    ++admitted;
                    break;
                default:
                    break;
            }
        }
        assertTrue(admitted > 0,
                "stablehlo lane has zero admitted cells (CENTRAL_TYPED_ADMISSION/EMIT; SUPPLY and "
                        + "NATIVE_DEFERRED are not admission); its census verdicts: " + verdicts);
    }
}
