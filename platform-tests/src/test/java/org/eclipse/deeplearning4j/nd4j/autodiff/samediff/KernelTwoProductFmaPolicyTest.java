/* SPDX-License-Identifier: Apache-2.0 */
package org.eclipse.deeplearning4j.nd4j.autodiff.samediff;

import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.MethodSource;

import java.util.stream.Stream;

/** Native body/tail determinism plus real compiled-lane execution, F32/F64. */
class KernelTwoProductFmaPolicyTest extends FmaContractionBodyTailDeterminismTest {
    static Stream<Object[]> cases() {
        return KernelSpecLaneRowParityTest.twoProductFmaCases();
    }

    @ParameterizedTest(name = "{0}")
    @MethodSource("cases")
    void nativeDerivedPolicyEmitsAndMatches(String label, Runnable parity) {
        parity.run();
    }
}
