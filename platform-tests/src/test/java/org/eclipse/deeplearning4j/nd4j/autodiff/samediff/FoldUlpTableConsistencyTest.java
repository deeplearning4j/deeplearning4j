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

import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.nd4j.common.tests.tags.NativeTag;
import org.nd4j.linalg.api.buffer.DataType;

import java.util.ArrayList;
import java.util.EnumSet;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Set;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * The fold facts of {@code FoldUlpBounds.h} (ADR-0184 decision 5) against their one Java reader ({@link FoldUlp}),
 * read from the live catalog inventory. It asserts the facts every fold comparison relies on and no measured figure:
 *
 * <ul>
 *   <li>the two family vocabularies are the same set ({@code FOLD_FAMILY} lines against {@link FoldUlp.Family});</li>
 *   <li>the Java copy of the ceiling formulas ({@link FoldUlp#ceilingUlp(FoldUlp.Family, DataType, double, double)})
 *       agrees with every {@code FOLD_ULP_CEILING} line the native side prints, and every family has a ceiling at
 *       each floating dtype, with the corpus point the longest;</li>
 *   <li>every registered lane states its fold order ({@code ENGINE_FOLD_ORDER}, read off its own tensor table) next
 *       to its contraction order, native states its own once ({@code NATIVE_FOLD_ORDER}), and every eager helper
 *       engine resolves to an order;</li>
 *   <li>every lowering lane the artifact registers folds in FRAMEWORK order (it expands the fold in native's own
 *       association, so a residual is a lowering defect, never a bound);</li>
 *   <li>every {@code FOLD_ROW} names a registered row and a family of the vocabulary, and each family that a
 *       registered row structure can express is represented by at least one row.</li>
 * </ul>
 *
 * <pre>
 *   cd platform-tests &amp;&amp; mvn test -Dbackend.artifactId=nd4j-native -Dtest=FoldUlpTableConsistencyTest \
 *       2&gt;&amp;1 | tee /tmp/fold-ulp-table-consistency-cpu.log
 *   cd platform-tests &amp;&amp; mvn test -Dbackend.artifactId=nd4j-cuda-12.9 -Dtest=FoldUlpTableConsistencyTest \
 *       2&gt;&amp;1 | tee /tmp/fold-ulp-table-consistency-cuda.log
 * </pre>
 */
@NativeTag
@Tag("dsp")
public class FoldUlpTableConsistencyTest {

    private static final DataType[] DTYPES = {DataType.HALF, DataType.BFLOAT16, DataType.FLOAT, DataType.DOUBLE};

    /** The lanes that EXPAND every fold in native's association (FoldUlpBounds.h's loweringLane rows). */
    private static final String[] LOWERING_LANES =
            {"triton", "nvrtc", "ptx", "vulkan", "levelzero", "cpu_mlir", "mlx", "stablehlo"};

    private static final Pattern ENGINE_CONTRACTION_ORDER =
            Pattern.compile("^ENGINE_CONTRACTION_ORDER (\\S+) ", Pattern.MULTILINE);
    private static final Pattern NATIVE_FOLD_ORDER = Pattern.compile("^NATIVE_FOLD_ORDER ", Pattern.MULTILINE);
    private static final Pattern HELPER_ENGINE =
            Pattern.compile("^CONTRACTION_HELPER_ENGINE (\\S+) (\\S+)$", Pattern.MULTILINE);
    private static final Pattern CEILING =
            Pattern.compile("^FOLD_ULP_CEILING (\\S+) (\\S+) (\\d+) (\\S+) (\\S+)$", Pattern.MULTILINE);
    private static final Pattern ROW = Pattern.compile("^FOLD_ROW (\\S+) (\\S+)$", Pattern.MULTILINE);
    /** KernelSpec.cpp prints a registered row's name quoted (reportQuote); a row name has no quote or backslash. */
    private static final Pattern CONTRACT_ROW = Pattern.compile("^CONTRACT_ROW \"([^\"]+)\"", Pattern.MULTILINE);

    /** Relative agreement of the Java and native ceiling formulas: both evaluate the same double expression. */
    private static final double FORMULA_AGREEMENT = 1e-12;

    @Test
    public void familyVocabularyMatches() {
        final String report = FoldUlp.inventoryReport();
        final List<String> nativeFamilies = FoldUlp.familyNames(report);
        final List<String> javaFamilies = new ArrayList<>();
        for (FoldUlp.Family family : FoldUlp.Family.values()) javaFamilies.add(family.name());
        assertFalse(nativeFamilies.isEmpty(), "the catalog inventory prints no FOLD_FAMILY line: the native "
                + "library predates FoldUlpBounds.h");
        assertEquals(javaFamilies, nativeFamilies, "FoldUlp.Family and FoldUlpBounds.h's FoldFamily must name the "
                + "same families in the same order");
    }

    @Test
    public void ceilingFormulasAgree() {
        final String report = FoldUlp.inventoryReport();
        int lines = 0;
        final Matcher m = CEILING.matcher(report);
        while (m.find()) {
            lines++;
            final FoldUlp.Family family = FoldUlp.Family.valueOf(m.group(1));
            final DataType dtype = DataType.valueOf(m.group(2));
            final double n = Double.parseDouble(m.group(3));
            final double aux = Double.parseDouble(m.group(4));
            // std::ostream prints an unbounded ceiling (gamma undefined at this n) as "inf": FoldUlp's one parser.
            final double nativeCeiling = FoldUlp.reportDouble(m.group(5));
            final double javaCeiling = FoldUlp.ceilingUlp(family, dtype, n, aux);
            final String context = "FOLD_ULP_CEILING " + family + " " + dtype + " n=" + (long) n + " aux=" + aux;
            if (Double.isInfinite(nativeCeiling) || Double.isInfinite(javaCeiling)) {
                assertEquals(nativeCeiling, javaCeiling, context + ": one side is unbounded and the other is not");
                continue;
            }
            assertTrue(nativeCeiling > 0.0, context + ": a ceiling must be positive, native printed " + nativeCeiling);
            assertEquals(nativeCeiling, javaCeiling, Math.abs(nativeCeiling) * FORMULA_AGREEMENT,
                    context + ": FoldUlp.ceilingCoefficient disagrees with FoldUlpBounds.h's foldCeilingCoefficient");
        }
        assertEquals(FoldUlp.Family.values().length * DTYPES.length * 2, lines,
                "every (family, dtype) must print its ceiling at the two lengths of foldCeilingPoints");
        for (FoldUlp.Family family : FoldUlp.Family.values()) {
            for (DataType dtype : DTYPES) {
                final double[] corpus = FoldUlp.corpusPoint(family, dtype, report);
                final double small = smallestCeilingLength(family, dtype, report);
                assertTrue(corpus[0] > small, family + "/" + dtype + ": the corpus point must be the longest of "
                        + "the printed ceiling lengths (" + corpus[0] + " vs " + small + ")");
                assertTrue(FoldUlp.ceilingUlp(family, dtype, report) > 0.0, family + "/" + dtype
                        + ": the corpus ceiling must be positive");
            }
        }
    }

    @Test
    public void everyRegisteredLaneStatesAFoldOrder() {
        final String report = FoldUlp.inventoryReport();
        final Set<String> contractionLanes = new LinkedHashSet<>();
        final Matcher lanes = ENGINE_CONTRACTION_ORDER.matcher(report);
        while (lanes.find()) contractionLanes.add(lanes.group(1));
        assertFalse(contractionLanes.isEmpty(), "the catalog inventory prints no ENGINE_CONTRACTION_ORDER line");
        // Both orders are printed from the same registered tensor tables, so the two lane sets are one set.
        assertEquals(contractionLanes, FoldUlp.engines(report), "every lane with a tensor table states both its "
                + "contraction order and its fold order (KernelSpecConsistency.cpp)");
        final Matcher nativeLines = NATIVE_FOLD_ORDER.matcher(report);
        int nativeCount = 0;
        while (nativeLines.find()) nativeCount++;
        assertEquals(1, nativeCount, "the catalog inventory states native's fold order exactly once");
        FoldUlp.nativeOrder(report);
        // Every helper engine a delegation comparison resolves has an order: its lane's, or VENDOR for an eager vendor.
        final Matcher helpers = HELPER_ENGINE.matcher(report);
        while (helpers.find()) FoldUlp.engineOrder(helpers.group(2), report);
    }

    @Test
    public void loweringLanesFoldInFrameworkOrder() {
        final String report = FoldUlp.inventoryReport();
        final Set<String> registered = FoldUlp.engines(report);
        for (String engine : LOWERING_LANES) {
            if (!registered.contains(engine)) continue;  // a lane this artifact does not register
            assertEquals(FoldUlp.Order.FRAMEWORK, FoldUlp.laneOrder(engine, report), engine + ": a lowering lane "
                    + "expands every fold in native's association and owes native its bits; a VENDOR order means its "
                    + "tensor table registers a translated REDUCE in library order");
        }
    }

    @Test
    public void foldRowsNameRegisteredRowsAndKnownFamilies() {
        final String report = FoldUlp.inventoryReport();
        final Set<String> registered = new LinkedHashSet<>();
        final Matcher rows = CONTRACT_ROW.matcher(report);
        while (rows.find()) registered.add(rows.group(1));
        assertFalse(registered.isEmpty(), "the catalog inventory prints no CONTRACT_ROW line to check FOLD_ROW against");

        final Set<FoldUlp.Family> represented = EnumSet.noneOf(FoldUlp.Family.class);
        final Matcher m = ROW.matcher(report);
        int lines = 0;
        while (m.find()) {
            lines++;
            final String row = m.group(1);
            assertTrue(registered.contains(row), "FOLD_ROW names '" + row + "', which is no registered row");
            represented.add(FoldUlp.Family.valueOf(m.group(2)));
            assertEquals(FoldUlp.Family.valueOf(m.group(2)), FoldUlp.familyOfRow(row, report),
                    "FoldUlp.familyOfRow must read the FOLD_ROW line of '" + row + "'");
        }
        assertTrue(lines > 0, "the catalog inventory prints no FOLD_ROW line");
        // GROUP_NORM and NORM1 are families of the measurement, not necessarily of a registered row structure; every
        // other family is a structure the registry carries today, so its classifier must find at least one row.
        final Set<FoldUlp.Family> expected = EnumSet.of(FoldUlp.Family.SUM, FoldUlp.Family.MEAN, FoldUlp.Family.PROD,
                FoldUlp.Family.NORM2, FoldUlp.Family.LOGSUMEXP, FoldUlp.Family.SOFTMAX, FoldUlp.Family.LOG_SOFTMAX,
                FoldUlp.Family.SOFTMAX_BP, FoldUlp.Family.LAYER_NORM, FoldUlp.Family.RMS_NORM,
                FoldUlp.Family.BATCH_NORM, FoldUlp.Family.LRN, FoldUlp.Family.AVG_POOL, FoldUlp.Family.RECURRENCE);
        final Set<FoldUlp.Family> missing = EnumSet.copyOf(expected);
        missing.removeAll(represented);
        assertTrue(missing.isEmpty(), "no FOLD_ROW classifies a row into " + missing + ": KernelSpecConsistency.cpp's "
                + "foldFamilyOfRow no longer recognizes a structure the registry carries");
    }

    private static double smallestCeilingLength(FoldUlp.Family family, DataType dtype, String report) {
        double smallest = Double.POSITIVE_INFINITY;
        final Matcher m = CEILING.matcher(report);
        while (m.find()) {
            if (m.group(1).equals(family.name()) && m.group(2).equals(dtype.name())) {
                smallest = Math.min(smallest, Double.parseDouble(m.group(3)));
            }
        }
        return smallest;
    }
}
