/*
 * Copyright (c) Eclipse Deeplearning4j
 * SPDX-License-Identifier: Apache-2.0
 */
package org.eclipse.deeplearning4j.nd4j.autodiff.samediff;

import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.parallel.Isolated;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ops.contract.KernelSpecContract;
import org.nd4j.linalg.api.ops.contract.KernelSpecContract.CoverageCell;
import org.nd4j.linalg.factory.Environment;
import org.nd4j.linalg.factory.Nd4j;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertThrows;

/**
 * ADR-0202 Decision 6: KernelSpecContract's coverage answers live in the coverage-sweep state
 * ({@code kernelSpecCoverageFingerprint()}) they were computed or installed under. A census installed under one state
 * answers in that state only. After a dispatch input changes, the reads answer that state's census, here the native
 * per-row census, which has no cell for an engine no lane registers. Once the input is restored, the installed census
 * answers again. A second install in the same state is refused. No sweep runs: the installed census is synthetic, and
 * the other state reads one row.
 */
@Tag("dsp")
@Isolated("Installs this JVM's whole coverage census and flips the process-wide allowHelpers switch")
class KernelSpecContractCoverageStateTest {

    private static final String WITNESS_ENGINE = "witness_engine";

    @Test
    void anInstalledCensusAnswersOnlyInTheStateItWasInstalledUnder() {
        KernelSpecContract add = KernelSpecContract.contract("add");
        assertNotNull(add, "the add row has no contract");
        String row = add.getName();
        String census = "{\"coverage\":[{\"engine\":\"" + WITNESS_ENGINE + "\",\"row\":\"" + row
                + "\",\"dtype\":{\"code\":" + DataType.FLOAT.toInt() + "},\"targetDtype\":null,\"key\":\"F32\","
                + "\"verdict\":\"DECLINE\",\"cause\":\"WITNESS\",\"detail\":\"installed by the witness\"}]}";

        Environment env = Nd4j.getEnvironment();
        boolean previous = env.helpersAllowed();
        try {
            // Surefire forks this class alone: nothing in this JVM has loaded a whole census yet.
            KernelSpecContract.installCoverageCensus(census);
            CoverageCell installed = KernelSpecContract.coverage(row, WITNESS_ENGINE, DataType.FLOAT);
            assertNotNull(installed, "the installed census must answer in the state it was installed under");
            assertEquals("WITNESS", installed.getCause());
            assertThrows(IllegalStateException.class, () -> KernelSpecContract.installCoverageCensus(census),
                    "a census is never installed over the whole census of the same state");

            env.allowHelpers(!previous);
            assertNull(KernelSpecContract.coverage(row, WITNESS_ENGINE, DataType.FLOAT),
                    "allowHelpers is a dispatch-epoch input: the changed state must answer its own (native) cells, never "
                            + "the census installed under the previous state");

            env.allowHelpers(previous);
            CoverageCell restored = KernelSpecContract.coverage(row, WITNESS_ENGINE, DataType.FLOAT);
            assertNotNull(restored, "restoring allowHelpers must restore the state, and with it the installed census");
            assertEquals("WITNESS", restored.getCause());
        } finally {
            env.allowHelpers(previous);
        }
    }
}
