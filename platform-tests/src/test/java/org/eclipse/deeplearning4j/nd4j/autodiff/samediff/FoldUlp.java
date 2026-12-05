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

import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ops.contract.KernelSpecContract;

import java.util.ArrayList;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Set;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

/**
 * The one consumer of who orders an engine's fold ({@code libnd4j/include/graph/kernelspec/FoldUlpBounds.h}
 * FoldOrder, ADR-0184 decision 5), the sibling of {@link ContractionUlp}. Parity against native is bit-exact where
 * both sides fold in native's association: a lane whose REDUCE expands, or whose own REDUCE statements are
 * native-exact, is {@link Order#FRAMEWORK}. A fold whose association the evaluator owns -- an eager vendor library,
 * a delegation lane whose emitted REDUCE is a library primitive not in native's order -- is {@link Order#VENDOR},
 * and is held to the worst-case reassociation envelope at the call's own fold length; a recurrence also needs its
 * steps' contractions to owe each other their bits ({@link ContractionUlp#oweBits}). Every fact is read off the
 * registrations natively and reaches a test only through the catalog inventory report
 * ({@code NativeOps#kernelSpecCatalogInventoryReport}); no figure is declared or maintained per engine:
 *
 * <ul>
 *   <li>{@code FOLD_FAMILY <family>} -- the family vocabulary, one line per {@link Family};</li>
 *   <li>{@code ENGINE_FOLD_ORDER <laneEngine> <FRAMEWORK|VENDOR>} -- every registered lane's fold order, from its own
 *       tensor table's REDUCE token; {@code NATIVE_FOLD_ORDER <FRAMEWORK|VENDOR>} -- native's on this artifact;</li>
 *   <li>{@code FOLD_ULP_CEILING <family> <dtype> <n> <aux> <ulp>} -- the worst-case reassociation envelope at two
 *       fold lengths per (family, dtype), the longest the corpus length of the measurement, in {@code unit(dtype)}
 *       of the output per unit of the fold's magnitude {@code M} ({@link FoldMagnitude}, {@link
 *       ContractionUlp#unit}); {@link #ceilingCoefficient} is this class's copy of the formulas, and
 *       {@code FoldUlpTableConsistencyTest} ties the two together;</li>
 *   <li>{@code FOLD_ROW <row> <family>} -- the family of a catalog row, read natively off the row's own structure
 *       (its norm, reduce, convolution or recurrence expansion, or the shape of its reduction triple), never off
 *       its name.</li>
 * </ul>
 *
 * <p>There is no fallback: an engine the report states no order for FAILS ({@link #engineOrder}).
 */
public final class FoldUlp {
    private FoldUlp() {
    }

    private static final Pattern ENGINE_ORDER =
            Pattern.compile("^ENGINE_FOLD_ORDER (\\S+) (FRAMEWORK|VENDOR)$", Pattern.MULTILINE);
    private static final Pattern NATIVE_ORDER =
            Pattern.compile("^NATIVE_FOLD_ORDER (FRAMEWORK|VENDOR)$", Pattern.MULTILINE);
    private static final Pattern HELPER_ENGINE =
            Pattern.compile("^CONTRACTION_HELPER_ENGINE (\\S+) (\\S+)$", Pattern.MULTILINE);
    private static final Pattern HELPER_ENGINE_LANE =
            Pattern.compile("^HELPER_ENGINE_LANE (\\S+) (\\S+)$", Pattern.MULTILINE);
    private static final Pattern CEILING =
            Pattern.compile("^FOLD_ULP_CEILING (\\S+) (\\S+) (\\d+) (\\S+) (\\S+)$", Pattern.MULTILINE);
    private static final Pattern ROW = Pattern.compile("^FOLD_ROW (\\S+) (\\S+)$", Pattern.MULTILINE);
    private static final Pattern FAMILY = Pattern.compile("^FOLD_FAMILY (\\S+)$", Pattern.MULTILINE);

    /**
     * The ways of folding the table declares. Spelled like {@code FoldFamily} in FoldUlpBounds.h: {@code
     * FoldUlpTableConsistencyTest} asserts the two vocabularies are the same set.
     */
    public enum Family {
        SUM(0), MEAN(1), PROD(0), NORM1(0), NORM2(1), LOGSUMEXP(1), SOFTMAX(1), LOG_SOFTMAX(1), SOFTMAX_BP(2),
        LAYER_NORM(9), GROUP_NORM(9), RMS_NORM(6), BATCH_NORM(7), LRN(3), AVG_POOL(1), RECURRENCE(8),
        SUM_SQUARES(0), MEAN_SQUARES(1), L2_NORMALIZE(3), LAYER_NORM_BP(14), LAYER_NORM_BP_STORED(14);

        private final int epilogueRoundings;

        Family(int epilogueRoundings) {
            this.epilogueRoundings = epilogueRoundings;
        }

        /** The separately rounded accumulator-type operations after the fold, per side (per step for a recurrence):
         *  the {@code k} of the ceiling formulas in FoldUlpBounds.h. */
        public int epilogueRoundings() {
            return epilogueRoundings;
        }
    }

    /** Who orders a fold, as the native inventory reports it (FoldUlpBounds.h FoldOrder). */
    public enum Order { FRAMEWORK, VENDOR }

    // ---- the report ----------------------------------------------------------------------------------

    /** The live catalog inventory every fact is read from (the contraction reader's, one report). */
    public static String inventoryReport() {
        return ContractionUlp.inventoryReport();
    }

    /** The fold order of the lane registered as {@code engine}; FAILS when the inventory carries no line for it. */
    public static Order laneOrder(String engine, String report) {
        final Matcher m = ENGINE_ORDER.matcher(report);
        while (m.find()) {
            if (m.group(1).equals(engine)) return Order.valueOf(m.group(2));
        }
        throw new AssertionError("the catalog inventory carries no ENGINE_FOLD_ORDER line for the lane '" + engine
                + "' (KernelSpecConsistency.cpp prints one per registered lane, from its own tensor table)");
    }

    /** The order of native's own folds on this artifact; FAILS when the inventory carries no line for it. */
    public static Order nativeOrder(String report) {
        final Matcher m = NATIVE_ORDER.matcher(report);
        if (m.find()) return Order.valueOf(m.group(1));
        throw new AssertionError("the catalog inventory carries no NATIVE_FOLD_ORDER line (KernelSpecConsistency.cpp)");
    }

    /**
     * The fold order of the engine a comparison names: a registered lane's own {@code ENGINE_FOLD_ORDER}; for a
     * helper engine whose helpers execute a lane eagerly ({@code HELPER_ENGINE_LANE <helperEngine> <lane>}), that
     * lane's order; or {@link Order#VENDOR} for an eager vendor helper's engine (the target of a {@code
     * CONTRACTION_HELPER_ENGINE} line: its REDUCE/1 and NORM/1 mappings are the vendor's own folds). FAILS when the
     * report states none of them for {@code engine}.
     */
    public static Order engineOrder(String engine, String report) {
        final Matcher lane = ENGINE_ORDER.matcher(report);
        while (lane.find()) {
            if (lane.group(1).equals(engine)) return Order.valueOf(lane.group(2));
        }
        final Matcher laneBacked = HELPER_ENGINE_LANE.matcher(report);
        while (laneBacked.find()) {
            if (laneBacked.group(1).equals(engine)) return laneOrder(laneBacked.group(2), report);
        }
        final Matcher helper = HELPER_ENGINE.matcher(report);
        while (helper.find()) {
            if (helper.group(2).equals(engine)) return Order.VENDOR;
        }
        throw new AssertionError("the catalog inventory states no fold order for '" + engine
                + "': neither an ENGINE_FOLD_ORDER lane, a HELPER_ENGINE_LANE lane-backed helper engine, nor a "
                + "CONTRACTION_HELPER_ENGINE vendor helper engine");
    }

    /** Whether two folds owe each other their bits: only when both are the framework's own. */
    public static boolean oweBits(Order left, Order right) {
        return left == Order.FRAMEWORK && right == Order.FRAMEWORK;
    }

    /**
     * Whether {@code engine}'s {@code family} fold at output {@code dtype} owes native its bits: both fold orders are
     * FRAMEWORK, and for a {@link Family#RECURRENCE} the steps' contractions owe each other theirs too ({@link
     * ContractionUlp#engineOrder}, {@link ContractionUlp#nativeOrder}). Otherwise the comparison is held to the
     * envelope ({@link FoldMagnitude#envelopeBound}).
     */
    public static boolean oweBits(String engine, Family family, DataType dtype, String report) {
        if (!oweBits(engineOrder(engine, report), nativeOrder(report))) return false;
        if (family != Family.RECURRENCE) return true;
        return ContractionUlp.oweBits(ContractionUlp.engineOrder(engine, report),
                ContractionUlp.nativeOrder(dtype, report));
    }

    /** {@link #oweBits(String, Family, DataType, String)} against the live inventory. */
    public static boolean oweBits(String engine, Family family, DataType dtype) {
        return oweBits(engine, family, dtype, inventoryReport());
    }

    /**
     * The family of the catalog row {@code row} (its registered name or an alias), or {@code null} when the row is
     * no fold. Read from the report's {@code FOLD_ROW} lines, which the native side states from the row's own
     * structure: this reader keeps no row-name table.
     */
    public static Family familyOfRow(String row, String report) {
        final KernelSpecContract contract = KernelSpecContract.contract(row);
        final String registered = contract == null ? row : contract.getName();
        final Matcher m = ROW.matcher(report);
        while (m.find()) {
            if (m.group(1).equals(registered)) return Family.valueOf(m.group(2));
        }
        return null;
    }

    /** Every {@code FOLD_FAMILY} the report names, in report order. */
    public static List<String> familyNames(String report) {
        final List<String> names = new ArrayList<>();
        final Matcher m = FAMILY.matcher(report);
        while (m.find()) names.add(m.group(1));
        return names;
    }

    /** Every lane the report states a fold order for, in report order. */
    public static Set<String> engines(String report) {
        final Set<String> engines = new LinkedHashSet<>();
        final Matcher m = ENGINE_ORDER.matcher(report);
        while (m.find()) engines.add(m.group(1));
        return engines;
    }

    /** Every helper engine the report states a fold order for ({@link #engineOrder}): the target of a {@code
     *  CONTRACTION_HELPER_ENGINE} line or the helper engine of a {@code HELPER_ENGINE_LANE} line, in report order. */
    public static Set<String> helperEngines(String report) {
        final Set<String> engines = new LinkedHashSet<>();
        final Matcher helper = HELPER_ENGINE.matcher(report);
        while (helper.find()) engines.add(helper.group(2));
        final Matcher laneBacked = HELPER_ENGINE_LANE.matcher(report);
        while (laneBacked.find()) engines.add(laneBacked.group(1));
        return engines;
    }

    /** Every catalog row the report classifies as a fold, in report order. */
    public static List<String> foldRows(String report) {
        final List<String> rows = new ArrayList<>();
        final Matcher m = ROW.matcher(report);
        while (m.find()) rows.add(m.group(1));
        return rows;
    }

    // ---- the ceiling ---------------------------------------------------------------------------------

    /**
     * The corpus point of {@code family} at {@code dtype}: the {@code {n, aux}} of the longest {@code
     * FOLD_ULP_CEILING} line the report states (n the fold length or window, aux the LRN beta or the recurrence's
     * step count), the length FoldUlpMeasurementTest folds.
     */
    public static double[] corpusPoint(Family family, DataType dtype, String report) {
        double[] corpus = null;
        final Matcher m = CEILING.matcher(report);
        while (m.find()) {
            if (!m.group(1).equals(family.name()) || !m.group(2).equals(dtype.name())) continue;
            final double n = Double.parseDouble(m.group(3));
            if (corpus == null || n > corpus[0]) corpus = new double[]{n, reportDouble(m.group(4))};
        }
        if (corpus == null) {
            throw new AssertionError("the catalog inventory carries no FOLD_ULP_CEILING line for " + family + "/"
                    + dtype + ": the native library predates the fold envelope (FoldUlpBounds.h)");
        }
        return corpus;
    }

    /**
     * The worst-case reassociation envelope of {@code family} at the corpus point, in {@link ContractionUlp#unit} of
     * the output per unit of M.
     */
    public static double ceilingUlp(Family family, DataType dtype, String report) {
        final double[] corpus = corpusPoint(family, dtype, report);
        final Matcher m = CEILING.matcher(report);
        while (m.find()) {
            if (m.group(1).equals(family.name()) && m.group(2).equals(dtype.name())
                    && Double.parseDouble(m.group(3)) == corpus[0]) {
                return reportDouble(m.group(5));
            }
        }
        throw new AssertionError("unreachable: the corpus point of " + family + "/" + dtype + " has no line");
    }

    /**
     * A number the native report printed with {@code std::ostream}: an unbounded ceiling (gamma undefined at that n)
     * prints as {@code inf} and a negative one as {@code -inf}, which {@link Double#parseDouble} rejects.
     */
    static double reportDouble(String text) {
        if ("inf".equals(text)) return Double.POSITIVE_INFINITY;
        if ("-inf".equals(text)) return Double.NEGATIVE_INFINITY;
        if ("nan".equals(text) || "-nan".equals(text)) return Double.NaN;
        return Double.parseDouble(text);
    }

    /** The unit-roundoff form of gamma_k = k a / (1 - k a): infinity once {@code k a >= 1}, 0 for an empty fold. */
    static double gamma(double k, double accumulatorRoundoff) {
        if (k <= 0.0) return 0.0;
        if (k * accumulatorRoundoff >= 1.0) return Double.POSITIVE_INFINITY;
        return k * accumulatorRoundoff / (1.0 - k * accumulatorRoundoff);
    }

    /**
     * The worst-case coefficient of M at fold length {@code n} (and {@code aux}: the LRN beta, the recurrence's
     * step count): {@code |native - engine| <= coefficient * M} for ANY association of the fold. This class's copy
     * of FoldUlpBounds.h's foldCeilingCoefficient, the clamp a comparison at its own {@code n} needs
     * ({@link FoldMagnitude#envelopeBound}); {@code FoldUlpTableConsistencyTest} asserts it agrees with the
     * native figure at every printed point. 0 for a dtype with no unit or an empty fold.
     */
    public static double ceilingCoefficient(Family family, DataType dtype, double n, double aux) {
        return ceilingCoefficient(family, dtype, n, aux, family.epilogueRoundings());
    }

    /**
     * {@link #ceilingCoefficient} at an explicit per-side epilogue rounding count {@code epilogueRoundings}: the
     * family's own count, or a vendor's larger declared one (COVERAGE_DELEGATION_FOLD_ROUNDINGS: oneDNN's softmax
     * rounds 1/S and then the product where native divides once). Never below the family's count.
     */
    public static double ceilingCoefficient(Family family, DataType dtype, double n, double aux,
                                            int epilogueRoundings) {
        if (!ContractionUlp.hasDeclaredDtype(dtype) || n < 1.0) return 0.0;
        final double u = MatmulContractionBound.unitRoundoff(dtype);
        final double a = Math.min(u, MatmulContractionBound.FLOAT_UNIT_ROUNDOFF);
        final double k = Math.max(family.epilogueRoundings(), epilogueRoundings);
        final double g1 = gamma(n - 1.0, a);
        final double gn = gamma(n, a);
        switch (family) {
            case SUM:
            case NORM1:
            case PROD:
            case MEAN:
            case AVG_POOL:
            case SOFTMAX_BP:
                return 2.0 * g1 + rounding(k, a, u, g1);
            case NORM2:
            case RMS_NORM:
                if (!(gn < 1.0)) return Double.POSITIVE_INFINITY;
                return gn / Math.sqrt(1.0 - gn) + rounding(k, a, u, gn);
            case SOFTMAX:
                if (!(g1 < 1.0)) return Double.POSITIVE_INFINITY;
                return 2.0 * g1 / ((1.0 - g1) * (1.0 - g1)) + rounding(k, a, u, g1);
            case LOGSUMEXP:
            case LOG_SOFTMAX:
                if (!(g1 < 1.0)) return Double.POSITIVE_INFINITY;
                return 2.0 * g1 / (1.0 - g1) + 2.0 * a * Math.log(n) + 2.0 * (k * a + u);
            case LAYER_NORM:
            case GROUP_NORM:
                return 2.0 * gn + rounding(k, a, u, gn);
            case BATCH_NORM:
                return rounding(k, a, u, 0.0);
            case LRN:
                return 2.0 * aux * gn + rounding(k, a, u, gn);
            case RECURRENCE:
                return aux * (2.0 * gn + 4.0 * u + 2.0 * k * a);
            case SUM_SQUARES:
            case LAYER_NORM_BP:
                return 2.0 * gn + rounding(k, a, u, gn);
            case MEAN_SQUARES: {
                // storageRound(x * x): the product's rounding, the storage rounding, then the n - 1 adds.
                final double e = gn + u * (1.0 + gn);
                return 2.0 * e + rounding(k, a, u, e);
            }
            case L2_NORMALIZE: {
                if (!(gn < 1.0)) return Double.POSITIVE_INFINITY;
                final double root = Math.sqrt(1.0 - gn);
                return gn / (root * root * root) + rounding(k, a, u, 1.0 / root - 1.0);
            }
            case LAYER_NORM_BP_STORED:
                // Each of the k stored steps rounds at a and then to storage at u; eps's own store is one u more.
                return 2.0 * gn + 2.0 * (k * a + (k + 1.0) * u) * (1.0 + gn);
            default:
                throw new IllegalArgumentException("no ceiling for " + family);
        }
    }

    /** {@link #ceilingCoefficient} in {@link ContractionUlp#unit} of the output. */
    public static double ceilingUlp(Family family, DataType dtype, double n, double aux) {
        return ceilingCoefficient(family, dtype, n, aux) / ContractionUlp.unit(dtype);
    }

    /** {@code k} accumulator-type roundings and the store's, on each side, of a value of magnitude at most
     *  {@code (1 + g) M}. */
    private static double rounding(double k, double a, double u, double g) {
        return 2.0 * (k * a + u) * (1.0 + g);
    }
}
