/*
 *  ******************************************************************************
 *  *
 *  *
 *  * This program and the accompanying materials are made available under the
 *  * terms of the Apache License, Version 2.0 which is available at
 *  * https://www.apache.org/licenses/LICENSE-2.0.
 *  *
 *  *  See the NOTICE file distributed with this work for additional
 *  *  information regarding copyright ownership.
 *  * Unless required by applicable law or agreed to in writing, software
 *  * distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
 *  * WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the
 *  * License for the specific language governing permissions and limitations
 *  * under the License.
 *  *
 *  * SPDX-License-Identifier: Apache-2.0
 *  *****************************************************************************
 */
package org.eclipse.deeplearning4j.nd4j.autodiff.samediff;

import org.junit.jupiter.api.Test;
import org.nd4j.linalg.api.buffer.DataType;

import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * ADR-0203 section 9: the ladder precision envelope's comparison
 * ({@link KernelCatalogComparison#ladderPrecisionFailure}) on hand-built envelopes, with no native call. Check 2 is
 * {@code |native - round_T(wide)| <= R_T + R_W + 0.5 ulp_T} for a body-walk envelope (ruling 9a13c901), with
 * {@code |native - centre|} added only on a RowGraph envelope's side, whose centre is native's walk. The negative
 * cases inject a reading the envelope must reject -- R + 2 ULP from the wide-rounded reference, a run outside its
 * own envelope -- so a comparator that accepts too much fails here before it hides a defect in the sweep.
 */
public class LadderPrecisionEnvelopeComparatorTest {

    private static final DataType T = DataType.FLOAT;
    /** One FLOAT ULP at 1.0. */
    private static final double ULP = TranscendentalUlp.spacing(1.0, T);
    /** The narrow call's radius in these cases. */
    private static final double R = 4.0 * ULP;
    private static final boolean BODY = false;
    private static final boolean WALK = true;

    private static double[] of(double... values) {
        return values;
    }

    private static double caseThree(double radius) {
        return Math.copySign(radius, -1.0);
    }

    /** The comparison of one narrow call (centre, radius, kind) against an exact wide run of 1.0 per element. */
    private static String judge(double[] narrow, double[] wideRounded, double[] centreN, double[] radiusN,
                                boolean walkN) {
        final double[] wide = wideRounded.clone();
        return KernelCatalogComparison.ladderPrecisionFailure(T, narrow, wideRounded, wide, centreN, radiusN, walkN,
                wide.clone(), new double[narrow.length], BODY);
    }

    @Test
    public void identicalRunsPass() {
        assertNull(judge(of(1.0), of(1.0), of(1.0), of(R), BODY));
    }

    @Test
    public void bodyReadingAtTheBoundPasses() {
        // The narrow run lies R from its centre (check 1 holds) and R + 0.5 ULP from the wide-rounded reference:
        // exactly R_T + R_W + 0.5 ULP with R_W = 0.
        final double narrow = 1.0 + R + 0.5 * ULP;
        assertNull(judge(of(narrow), of(1.0), of(1.0 + 0.5 * ULP), of(R), BODY));
    }

    @Test
    public void bodyReadingAtRPlusTwoUlpFails() {
        // The R + 2 ULP injection. The narrow run is R from its own centre, so check 1 holds, and the r1 comparison
        // (|n - c| + R + ...) would have accepted up to 2R + 0.5 ULP. The tightened check 2 does not: the exact
        // value is within R of native's reading and equals the exact wide run, so R + 2 ULP is a defect.
        final double narrow = 1.0 + R + 2.0 * ULP;
        final String failure = judge(of(narrow), of(1.0), of(1.0 + 2.0 * ULP), of(R), BODY);
        assertNotNull(failure, "a narrow reading R + 2 ULP from the wide-rounded reference must fail");
        assertTrue(failure.contains("outside the ladder precision envelope"), failure);
        assertTrue(failure.contains("[0]"), failure);
    }

    @Test
    public void walkReadingAtRPlusTwoUlpFails() {
        // A RowGraph envelope whose centre is native's own walk (|n - c| = 0): the bound is R + 0.5 ULP.
        final double narrow = 1.0 + R + 2.0 * ULP;
        final String failure = judge(of(narrow), of(1.0), of(narrow), of(R), WALK);
        assertNotNull(failure);
        assertTrue(failure.contains("outside the ladder precision envelope"), failure);
    }

    @Test
    public void walkCentreDistanceJoinsOnlyOnTheWalkSide() {
        // Native's bits differ from its RowGraph walk by R (a fused kernel): |n - exact| <= |n - c| + R = 2R. The
        // same numbers on a body-walk envelope fail.
        final double narrow = 1.0 + 1.5 * R;
        assertNull(judge(of(narrow), of(1.0), of(1.0 + 0.5 * R), of(R), WALK));
        assertNotNull(judge(of(narrow), of(1.0), of(1.0 + 0.5 * R), of(R), BODY));
    }

    @Test
    public void injectionFailsBesideAcceptedElements() {
        // One accepted element does not carry a rejected one.
        final double accepted = 1.0 + ULP;
        final double injected = 1.0 + R + 2.0 * ULP;
        final String failure = judge(of(accepted, injected), of(1.0, 1.0), of(accepted, 1.0 + 2.0 * ULP), of(R, R),
                BODY);
        assertNotNull(failure);
        assertTrue(failure.startsWith("1/2 "), failure);
        assertTrue(failure.contains("[1]"), failure);
    }

    @Test
    public void narrowRunOutsideItsOwnEnvelopeFails() {
        // The centre is not native's program: native sits R + 2 ULP from it.
        final double narrow = 1.0 + R + 2.0 * ULP;
        final String failure = judge(of(narrow), of(1.0), of(1.0), of(R), BODY);
        assertNotNull(failure);
        assertTrue(failure.contains("narrow run") && failure.contains("not native's"), failure);
    }

    @Test
    public void wideRunOutsideItsOwnEnvelopeFails() {
        final double wide = 1.0 + 2.0 * ULP;
        final String failure = KernelCatalogComparison.ladderPrecisionFailure(T, of(1.0 + ULP), of(1.0 + 2.0 * ULP),
                of(wide), of(1.0 + ULP), of(R), BODY, of(1.0), of(0.0), BODY);
        assertNotNull(failure);
        assertTrue(failure.contains("wide run") && failure.contains("not native's"), failure);
    }

    @Test
    public void caseThreeElementAdmitsAnInfinity() {
        final double max = Float.MAX_VALUE;
        assertNull(judge(of(Double.POSITIVE_INFINITY, 1.0), of(max, 1.0), of(max, 1.0), of(caseThree(R * max), 0.0),
                BODY));
    }

    @Test
    public void unmarkedInfinityFails() {
        final double max = Float.MAX_VALUE;
        final String failure = judge(of(Double.POSITIVE_INFINITY), of(max), of(Double.POSITIVE_INFINITY), of(0.0),
                BODY);
        assertNotNull(failure);
        assertTrue(failure.contains("value class"), failure);
    }

    @Test
    public void allCaseThreeOutputCarriesNoEvidence() {
        final String failure = judge(of(Double.POSITIVE_INFINITY), of(Float.MAX_VALUE), of(Float.MAX_VALUE),
                of(caseThree(Double.POSITIVE_INFINITY)), BODY);
        assertNotNull(failure);
        assertTrue(failure.contains("no evidence"), failure);
    }
}
