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
 *  *  SPDX-License-Identifier: Apache-2.0
 *  *****************************************************************************
 */
package org.eclipse.deeplearning4j.nd4j.autodiff.samediff;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.linalg.api.buffer.DataBuffer;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.api.shape.Shape;
import org.nd4j.linalg.factory.Nd4j;

import java.util.ArrayList;
import java.util.Collections;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.TreeMap;
import java.util.regex.Matcher;
import java.util.regex.Pattern;
import java.util.stream.Collectors;
import java.util.stream.Stream;

import static org.eclipse.deeplearning4j.nd4j.autodiff.samediff.KernelCatalogConstruction.*;
import static org.eclipse.deeplearning4j.nd4j.autodiff.samediff.KernelCatalogReference.*;
import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assertions.fail;

/**
 * Closes the one gap {@code /tmp/coverage-remaining-plan.md} section 1 names explicitly: no
 * existing test joins "every {@code declarable/*} identity the native census admits" x "every
 * dtype its own {@code nativeDtypeMask} carries" into one case list, gated on nothing but native
 * admission itself.
 *
 * <p><b>Why this differs from {@link KernelSpecLaneRowParityTest}.</b> That class's own
 * {@code casesStream()} is gated by graph-LANE admission ({@code COVERAGE <engine> <row> <dtype>}
 * lines, {@code engine} one of {@code CPU_MLIR}/{@code OPENVINO}/.../{@code TPU}) -- a
 * {@code (identity, dtype)} cell every graph lane declines, or that belongs to a row no graph lane
 * has coverage for at all, is structurally invisible to it. This class instead sources cases from
 * {@code Nd4j.getNativeOps().kernelSpecCatalogReport()}'s {@code COVERAGE_NATIVE <identity.key>
 * DECLARABLE|LEGACY <primary> <cpu> <cuda> <nativeDtypeMask> <row>} lines
 * ({@code KernelLaneCoverage.cpp}'s {@code nativeCoverageIdentities()}/export loop) -- one line per
 * identity, naming its own dtype mask directly -- filtered to {@code kind == DECLARABLE}, crossed
 * with every dtype that mask carries. No graph lane verdict gates a case here.
 *
 * <p><b>Construction.</b> Reuses {@link KernelCatalogConstruction}'s shared recipe wholesale
 * ({@code parseBuildRows}/{@code sampleInputsFor}/{@code buildEagerOpAtOutputDtype}/
 * {@code missingBuilderKind}), joined through the {@code <row>} field {@code COVERAGE_NATIVE}
 * itself names (the same row name {@code COVERAGE_BUILD} keys on) -- never a second construction
 * path. A row this shared recipe cannot build still gets a {@code Case} (visible in the
 * parameterized list) that FAILS, never a silent skip: every unbuildable declarable here is a
 * coverage defect, and the resulting failure list is the worklist. Every failure message starts
 * with {@code <CLASS>: declarable/<op>} ({@code NO_KERNELSPEC_ROW}, {@code NEEDS_BUILDER},
 * {@code CATALOG_DRIFT}, {@code OUTPUT_DTYPE_IGNORED}, {@code REFERENCE_PATH_MISMATCH},
 * {@code LADDER_MISMATCH}, {@code NONDETERMINISTIC}) so a failing-case log rolls up mechanically
 * into one per-op worklist; {@link #reportCaseGenerationAndTierBreakdown} prints the same roll-up
 * ahead of any failure.
 *
 * <p><b>Execution.</b> Eager {@code DynamicCustomOp} + {@code Nd4j.exec} (the same idiom
 * {@code DelegationCatalogParityTest} uses), never a DSP-compiled graph -- this guarantees the
 * {@code native} {@code OpCoverageLedger} lane is credited regardless of which graph lanes are
 * even present in this build. Vendor platform helpers are disabled for the run
 * ({@code Environment#allowHelpers(false)}) so a helper can never stand in for the native kernel
 * body being measured.
 *
 * <p><b>Output-dtype cells.</b> A generator-style row's dtype cell is its OUTPUT
 * ({@link BuildRow#cellIsOutput}: every input is a fixed literal, or the row declares a DArg). The
 * requested dtype is handed to the op the way its native shape function reads it
 * ({@link KernelCatalogConstruction#buildEagerOpAtOutputDtype}: {@code D_ARG(0)}, a catalog IArg
 * named {@code dtype}, or {@code T_ARG(0)} for {@code eye}), and the produced output dtype must then
 * EQUAL the swept dtype. An op whose descriptor admits a dtype but whose native shape function
 * ignores every one of those conventions fails {@code OUTPUT_DTYPE_IGNORED} -- a native defect on
 * the worklist, never a reclassified or skipped cell.
 *
 * <p><b>Reference, by tier.</b> Every buildable cell gets the graph-path reference, then exactly
 * one of two value tiers named in its display name:
 * <ul>
 *   <li><b>Graph-path reference</b> (every buildable, non-string cell, before the value tier): the
 *   SAME {@link KernelCatalogReference#nativePrimitiveReferenceOutputs} the lane parity oracle uses -- the
 *   op through a SameDiff graph, DSP off, helpers off -- compared with the eager result through
 *   {@link KernelCatalogComparison#assertOutputMatches}. It independently proves the graph path
 *   (placeholder typing, output-dtype resolution, executor dispatch) agrees with the eager path;
 *   it is NOT a second implementation of the op's math (see {@link KernelCatalogReference}).
 *   <li><b>Ladder (no suffix).</b> The op is not stateful and the identity's own
 *   {@code nativeDtypeMask} admits a dtype strictly wider, in the same numeric class, that is an
 *   EXACT superset of every value the narrow dtype can represent ({@link #widestAdmittedSameClass},
 *   via {@link DataType#resultType}). For an input cell the narrow-born dtype-cell operand is cast
 *   up (lossless by construction); for an output cell the identical inputs are reused and the wide
 *   dtype is requested as the output. The op is re-run at the wide dtype, that result cast back
 *   down, and the two compared through {@link KernelCatalogComparison#assertOutputMatches} (the SAME
 *   MATMUL-contraction/declared-ULP/raw-bit-exact dispatch every other catalog-driven test in this
 *   package already uses -- never a new, bespoke tolerance). An element its row declares a ruled divergence for
 *   (COVERAGE_BUILD_LADDER_DIVERGENCE: the declared input equals the declared pole, at a declared narrow output
 *   dtype) is excluded from that comparison, held to determinism, and named with its ruling
 *   ({@code LADDER_DECLARED_DIVERGENCE}).
 *   <li><b>{@code [contract-only]}.</b> Every other cell: no safe wider sibling is admitted in-class
 *   (DOUBLE/INT64/UINT64/BOOL, UTF8/16/32), or the op is stateful ({@code OP_TRAIT_STATEFUL}: it
 *   draws from or mutates implicit execution state, so a narrow-vs-wide value comparison would
 *   compare two different draws), or the cell is integral and its row declares {@code integerOverflow(WRAP)}
 *   (COVERAGE_BUILD_INT_OVERFLOW: integral arithmetic in a fixed width, which a wider run does not model even
 *   where the result is in range). Proven by running the identical construction twice (reseeding
 *   the framework generator identically first for a stateful op) and asserting output
 *   count/dtype/shape/raw-byte content are identical across both runs; for an output cell the
 *   dtype is also asserted equal to the swept dtype. Real evidence, honestly scoped, never
 *   mistaken in a report for a value-verified cell.
 * </ul>
 * A stateful op's graph-path reference starts from the same generator seed as the eager run
 * ({@link KernelCatalogReference#seedIteration}), so the two draw the same stream.
 */
public class NativeDeclarableDtypeSweepTest {

    // "COVERAGE_NATIVE <identity.key> LEGACY|DECLARABLE|LOGIC <primary> <cpu> <cuda> <mask> <row>"
    // (KernelLaneCoverage.cpp's nativeCoverageIdentities()/export loop). <mask> is a comma-joined
    // list of kernelDTypeBitNames()'s own short codes (plus the four hand-added F8/F8_E5M2/UTF8/
    // UTF16/UTF32 entries, nativeCoverageDtypes()), or "-" when the identity's own descriptor
    // admits none. <row> is "-" when identity.row is nullptr -- no KernelSpec row at all.
    private static final Pattern COVERAGE_NATIVE_IDENTITY = Pattern.compile(
            "^COVERAGE_NATIVE (\\S+) (LEGACY|DECLARABLE|LOGIC) (\\S+) (\\S+) (\\S+) (\\S+) (\\S+)$", Pattern.MULTILINE);

    /** "COVERAGE_BUILD_INT_OVERFLOW <row> SATURATE|WRAP|MODULAR" (KernelLaneCoverage.cpp, KernelSpec::integerOverflow):
     *  how the row's native op stores an integral result beyond its output type's range. A row without one is
     *  undeclared. */
    private static final Pattern COVERAGE_BUILD_INT_OVERFLOW = Pattern.compile(
            "^COVERAGE_BUILD_INT_OVERFLOW (\\S+) (SATURATE|WRAP|MODULAR)$", Pattern.MULTILINE);

    /** "COVERAGE_BUILD_LADDER_DIVERGENCE <row> <input> <pole> <dtypes> <ruling>" (KernelLaneCoverage.cpp,
     *  KernelSpec::ladderDivergences): at an element of {@code input} equal to {@code pole}, for a narrow output dtype
     *  in {@code dtypes}, native's value is a ruled contract the ladder does not reproduce. */
    private static final Pattern COVERAGE_BUILD_LADDER_DIVERGENCE = Pattern.compile(
            "^COVERAGE_BUILD_LADDER_DIVERGENCE (\\S+) (\\d+) (\\S+) (\\S+) (\\S+)$", Pattern.MULTILINE);

    /**
     * {@link KernelCatalogConstruction#dtypeFromCode} covers every {@code kernelDTypeBitNames()}
     * entry and the two FP8 entries (F8/F8_E5M2) {@code nativeCoverageDtypes()} appends after it,
     * but not the three string entries (UTF8/UTF16/UTF32) -- extended here, locally, rather than
     * widening the shared class, since every caller of the shared method today only ever sees
     * COVERAGE/COVERAGE_BUILD dtype codes of numeric operands, which never include the strings.
     */
    private static DataType dtypeFromNativeCode(String code) {
        DataType known = dtypeFromCode(code);
        if (known != null) return known;
        switch (code) {
            case "UTF8": return DataType.UTF8;
            case "UTF16": return DataType.UTF16;
            case "UTF32": return DataType.UTF32;
            default: return null;
        }
    }

    private static boolean isStringDtype(DataType dtype) {
        return dtype == DataType.UTF8 || dtype == DataType.UTF16 || dtype == DataType.UTF32;
    }

    /** {@code narrow} and {@code candidate} stay within the same numeric class for ladder-widening
     *  purposes: both floating, or both integer with the SAME signedness, or both BOOL. Never
     *  float<->int or signed<->unsigned -- {@link DataType#resultType} alone is not enough to guard
     *  that (it deliberately crosses kind/signedness for ordinary arithmetic promotion). */
    private static boolean sameNumericClass(DataType narrow, DataType candidate) {
        if (narrow == DataType.BOOL || candidate == DataType.BOOL) return narrow == candidate;
        if (narrow.isFPType() != candidate.isFPType()) return false;
        if (narrow.isFPType()) return true;
        return narrow.isUnsigned() == candidate.isUnsigned();
    }

    /** {@code wide} holds every value of {@code narrow} exactly: the same type, or the type the ADR-0166
     *  promotion join of the two resolves to -- the exact-superset rule {@link #widestAdmittedSameClass}
     *  uses. The join ranks BOOL < integer < floating and returns its receiver for any other kind, so it
     *  cannot judge string types: string encodings are value-equivalent (each holds every code point),
     *  so a string type never narrows another, and a string never covers a non-string nor the reverse. */
    private static boolean neverNarrower(DataType narrow, DataType wide) {
        if (narrow == wide) return true;
        if (isStringDtype(narrow) || isStringDtype(wide)) return isStringDtype(narrow) && isStringDtype(wide);
        return wide.equals(narrow.resultType(wide));
    }

    /**
     * The widest same-class dtype {@code admitted} (this identity's own native dtype mask)
     * contains that is an EXACT value superset of {@code narrow}, or {@code null} when none is
     * admitted. "Exact superset" is answered by {@link DataType#resultType} itself -- the
     * authoritative ADR-0166 promotion join this codebase already uses everywhere else (mirrors
     * {@code DataTypeUtils::resultType} in libnd4j exactly) -- rather than a second, hand-rolled
     * precision table here: {@code candidate} qualifies iff {@code narrow.resultType(candidate)}
     * resolves to {@code candidate} itself, i.e. the join needed nothing narrower than
     * {@code candidate} to cover {@code narrow}. This is why BFLOAT16 is never chosen to widen HALF
     * (or vice versa): neither individually dominates the other under the join (it resolves to
     * FLOAT instead), so neither passes this check for the other.
     */
    private static DataType widestAdmittedSameClass(DataType narrow, Set<DataType> admitted) {
        return widestAdmittedCovering(narrow, narrow, admitted);
    }

    /** The widest dtype {@code admitted} holds in {@code classOf}'s numeric class that is an EXACT value superset of
     *  {@code narrow} (the same {@link DataType#resultType} join), or {@code null}. With {@code classOf == narrow} it
     *  is {@link #widestAdmittedSameClass}; the ladder's output-class sibling passes the narrow run's output dtype. */
    private static DataType widestAdmittedCovering(DataType classOf, DataType narrow, Set<DataType> admitted) {
        DataType best = null;
        for (DataType candidate : admitted) {
            if (candidate == narrow || !sameNumericClass(classOf, candidate)) continue;
            if (!candidate.equals(narrow.resultType(candidate))) continue; // candidate must fully cover narrow
            if (best == null || candidate.width() > best.width()) best = candidate;
        }
        return best;
    }

    private enum Tier { LADDER, CONTRACT_ONLY }

    /** One COVERAGE_BUILD_LADDER_DIVERGENCE declaration (KernelSpec::ladderDivergences). */
    private static final class LadderDivergence {
        final int input;
        final double pole;
        final Set<DataType> dtypes;
        final String ruling;

        LadderDivergence(int input, double pole, Set<DataType> dtypes, String ruling) {
            this.input = input;
            this.pole = pole;
            this.dtypes = dtypes;
            this.ruling = ruling;
        }
    }

    /** One {@code (declarable identity, dtype)} cell. {@code lane} stays {@code null} (inherited
     *  from {@link CatalogRow}): this suite has no lane concept at all, the same precedent {@link
     *  KernelCatalogComparison.DelegationCatalogRow} already set. */
    private static final class Case extends CatalogRow {
        final String identityKey;
        final String primaryOpName;
        final String rowName; // "-" when the identity has no KernelSpec row at all
        final boolean missingRow;
        final Set<DataType> admittedMask;
        /** The op draws from or mutates implicit execution state (native {@code OP_TRAIT_STATEFUL}). */
        final boolean stateful;
        final DataType wideDtype; // null => CONTRACT_ONLY
        final Tier tier;
        /** The graph-path reference ({@link KernelCatalogReference#nativePrimitiveReferenceOutputs}) covers this cell. */
        final boolean referenceCovered;
        /** The row's declared integer-overflow contract (COVERAGE_BUILD_INT_OVERFLOW): SATURATE, WRAP, MODULAR, or null. */
        final String integerOverflow;
        /** The row's declared ladder divergences (COVERAGE_BUILD_LADDER_DIVERGENCE); empty for every other row. */
        final List<LadderDivergence> ladderDivergences;
        /** Why a CONTRACT_ONLY cell has no ladder, printed with its determinism verdict; null for a LADDER cell. */
        final String contractOnlyReason;

        Case(String identityKey, String primaryOpName, String rowName, boolean missingRow, DataType dtype,
             BuildRow build, Set<DataType> admittedMask, List<ScalarRow> scalars, List<IArgRow> iArgs,
             List<LiteralIntRow> literalInts, IndexMovementRow indexMovement, List<AlignmentRow> alignments,
             MatmulRow matmul, SampleArgs sample, String integerOverflow,
             List<LadderDivergence> ladderDivergences) {
            super(null, dtype, build, scalars, iArgs, literalInts, indexMovement, alignments, matmul, sample);
            this.identityKey = identityKey;
            this.primaryOpName = primaryOpName;
            this.rowName = rowName;
            this.missingRow = missingRow;
            this.admittedMask = admittedMask;
            this.integerOverflow = integerOverflow;
            this.ladderDivergences = ladderDivergences;
            // The native descriptor's own trait, never a category-name guess: KernelCategory has no
            // RANDOM member (every RNG row registers as CONSTANT_GENERATION), so the category string
            // cannot identify a random op. OpTraits answers for the op actually constructed.
            this.stateful = build != null && OpTraits.has(effectiveOpNameFor(this), OpTraits.STATEFUL);
            // A bit reinterpretation (OP_TRAIT_CAST, bitcast) has no value-preserving wider sibling: widening the
            // input reinterprets different bytes (a different trailing axis, or a size the shape function refuses),
            // so "widen, re-run, round down" is inapplicable by contract, not a tolerance gap. It is CONTRACT_ONLY.
            final boolean bitReinterpretation =
                    build != null && OpTraits.has(effectiveOpNameFor(this), OpTraits.CAST);
            // A row declaring integerOverflow(WRAP) computes its integral results in a fixed width (crelu's Neg in T,
            // avgpool's ADR-0166 AggregateType<int32> = int32 window sum, a rotation by T's width): a wider run
            // differs even where the narrow result is in range (the narrow sum wrapped, the average did not leave the
            // range), so no widened re-run models an integral cell of it. Those cells are CONTRACT_ONLY by contract.
            final boolean fixedWidthIntegral = "WRAP".equals(integerOverflow) && dtype.isIntType();
            this.wideDtype = (build != null && !stateful && !bitReinterpretation && !fixedWidthIntegral)
                    ? widestAdmittedSameClass(dtype, admittedMask) : null;
            this.tier = wideDtype != null ? Tier.LADDER : Tier.CONTRACT_ONLY;
            this.contractOnlyReason = wideDtype != null ? null
                    : build == null ? "no construction recipe"
                    : stateful ? "stateful (OP_TRAIT_STATEFUL)"
                    : bitReinterpretation ? "bit reinterpretation (OP_TRAIT_CAST)"
                    : fixedWidthIntegral ? "integerOverflow=WRAP (integral arithmetic in a fixed width)"
                    : "no admitted in-class dtype exactly covers " + dtype;
            this.referenceCovered = build != null && !isStringDtype(dtype);
        }

        /** A sibling case at a different dtype, same identity/row/build/operand recipe -- used only
         *  to build the ladder tier's wide-dtype re-run through the exact same shared recipe. */
        Case asDtype(DataType newDtype) {
            return new Case(identityKey, primaryOpName, rowName, missingRow, newDtype, build, admittedMask,
                    scalars, iArgs, literalInts, indexMovement, alignments, matmul, sample, integerOverflow,
                    ladderDivergences);
        }

        @Override
        public String toString() {
            String suffix = (missingRow || build == null || tier == Tier.LADDER) ? "" : "[contract-only]";
            return "native/" + primaryOpName + "/" + dtype + suffix;
        }
    }

    /** {@code <CLASS>: declarable/<op> dtype=<dtype>} -- the machine-aggregatable head of every failure. */
    private static String label(String failureClass, Case c) {
        return failureClass + ": declarable/" + c.primaryOpName + " dtype=" + c.dtype;
    }

    /** True for a NEEDS_BUILDER row neither rescue path (input floor, fused member) can build. */
    private static boolean needsBuilderUnrescued(BuildRow build) {
        return "NEEDS_BUILDER".equals(build.verdict) && inputFloorFromReason(build.reason) <= 0
                && fusedMemberConstructionFromReason(build.reason) == null;
    }

    private static Stream<Case> casesStream() {
        // Depends on 245a6e6f inventory-native-mask-s r2 6ea2ffdc7d (COVERAGE_NATIVE in inventory).
        String inventory = Nd4j.getNativeOps().kernelSpecCatalogInventoryReport();
        assertTrue(inventory != null && !inventory.startsWith("CATALOG_INVENTORY_ERROR"),
                "kernelSpecCatalogInventoryReport failed: " + inventory);
        // COVERAGE_BUILD* lines describe every registered row regardless of the selected row; sweep one
        // registered row to fetch them without running the whole-catalog lane census.
        String firstRow = null;
        Matcher firstRowMatcher = COVERAGE_NATIVE_IDENTITY.matcher(inventory);
        while (firstRowMatcher.find()) {
            if (!"-".equals(firstRowMatcher.group(7))) {
                firstRow = firstRowMatcher.group(7);
                break;
            }
        }
        assertTrue(firstRow != null, "kernelSpecCatalogInventoryReport() has no COVERAGE_NATIVE line with a row");
        String buildReport = Nd4j.getNativeOps().kernelSpecRowSweepReport(firstRow);
        assertTrue(buildReport != null && !buildReport.startsWith("ROW_SWEEP_ERROR"),
                "kernelSpecRowSweepReport(" + firstRow + ") failed: " + buildReport);
        Map<String, BuildRow> builds = parseBuildRows(buildReport);
        assertFalse(builds.isEmpty(), "kernelSpecRowSweepReport(" + firstRow + ") emitted no COVERAGE_BUILD rows");
        Map<String, List<ScalarRow>> scalars = parseBuildScalars(buildReport);
        Map<String, List<IArgRow>> iArgs = parseBuildIArgs(buildReport);
        Map<String, List<LiteralIntRow>> literalInts = parseBuildLiteralInts(buildReport);
        Map<String, IndexMovementRow> indexMovements = parseIndexMovement(buildReport);
        Map<String, List<AlignmentRow>> alignments = parseAlignments(buildReport);
        Map<String, MatmulRow> matmulRows = parseMatmulRows(buildReport);
        Map<String, SampleArgs> samples = parseSampleArgs(buildReport);
        Map<String, String> integerOverflows = new TreeMap<>();
        Matcher overflow = COVERAGE_BUILD_INT_OVERFLOW.matcher(buildReport);
        while (overflow.find()) integerOverflows.put(overflow.group(1), overflow.group(2));
        Map<String, List<LadderDivergence>> divergencesByRow = new TreeMap<>();
        Matcher divergence = COVERAGE_BUILD_LADDER_DIVERGENCE.matcher(buildReport);
        while (divergence.find()) {
            Set<DataType> types = new LinkedHashSet<>();
            for (String code : divergence.group(4).split(",")) {
                DataType type = dtypeFromCode(code);
                assertTrue(type != null, "COVERAGE_BUILD_LADDER_DIVERGENCE names dtype code '" + code
                        + "', which dtypeFromCode does not know: " + divergence.group());
                types.add(type);
            }
            divergencesByRow.computeIfAbsent(divergence.group(1), rowKey -> new ArrayList<>()).add(
                    new LadderDivergence(Integer.parseInt(divergence.group(2)), Double.parseDouble(divergence.group(3)),
                            types, divergence.group(5)));
        }

        List<Case> cases = new ArrayList<>();
        Matcher m = COVERAGE_NATIVE_IDENTITY.matcher(inventory);
        boolean anyIdentity = false;
        while (m.find()) {
            anyIdentity = true;
            // LEGACY: KernelSpecLegacyIdentityParityTest's job. LOGIC: a LogicOp subclass has no native body
            // (LogicOp::validateAndExecute returns BAD_INPUT; SameDiff runs the control flow), so nothing to sweep.
            if (!"DECLARABLE".equals(m.group(2))) continue;
            String identityKey = m.group(1);
            String primary = m.group(3);
            String mask = m.group(6);
            String rowName = m.group(7);
            if ("-".equals(mask)) continue; // zero native dtypes admitted -- nothing to sweep

            Set<DataType> admitted = new LinkedHashSet<>();
            for (String code : mask.split(",")) {
                DataType dt = dtypeFromNativeCode(code);
                assertTrue(dt != null, "UNKNOWN_NATIVE_DTYPE_CODE: declarable/" + primary + " (COVERAGE_NATIVE "
                        + identityKey + "): unknown native dtype code '" + code + "' -- extend "
                        + "dtypeFromNativeCode in NativeDeclarableDtypeSweepTest; this is a central "
                        + "coverage-census defect, never a silently dropped dtype");
                admitted.add(dt);
            }

            boolean missingRow = "-".equals(rowName);
            BuildRow build = missingRow ? null : builds.get(rowName);
            List<ScalarRow> rowScalars = missingRow ? Collections.<ScalarRow>emptyList()
                    : scalars.getOrDefault(rowName, Collections.<ScalarRow>emptyList());
            List<IArgRow> rowIArgs = missingRow ? Collections.<IArgRow>emptyList()
                    : iArgs.getOrDefault(rowName, Collections.<IArgRow>emptyList());
            List<LiteralIntRow> rowLiterals = missingRow ? Collections.<LiteralIntRow>emptyList()
                    : literalInts.getOrDefault(rowName, Collections.<LiteralIntRow>emptyList());
            IndexMovementRow rowIndexMovement = missingRow ? null : indexMovements.get(rowName);
            List<AlignmentRow> rowAlignments = missingRow ? Collections.<AlignmentRow>emptyList()
                    : alignments.getOrDefault(rowName, Collections.<AlignmentRow>emptyList());
            MatmulRow rowMatmul = missingRow ? null : matmulRows.get(rowName);
            SampleArgs rowSample = missingRow ? SampleArgs.NONE : samples.getOrDefault(rowName, SampleArgs.NONE);

            for (DataType dtype : admitted) {
                cases.add(new Case(identityKey, primary, rowName, missingRow, dtype, build, admitted, rowScalars,
                        rowIArgs, rowLiterals, rowIndexMovement, rowAlignments, rowMatmul, rowSample,
                        missingRow ? null : integerOverflows.get(rowName),
                        missingRow ? Collections.<LadderDivergence>emptyList()
                                : divergencesByRow.getOrDefault(rowName, Collections.<LadderDivergence>emptyList())));
            }
        }
        assertTrue(anyIdentity, "kernelSpecCatalogInventoryReport() has no COVERAGE_NATIVE lines -- catalog regression "
                + "(KernelLaneCoverage.cpp's formatNativeIdentityMaskLines() export)");
        return cases.stream();
    }

    /** Every native array one case creates (samples, dups, results, the graph-path reference, the ladder
     *  arrays). Their native buffers are invisible to JavaCPP's byte accounting, so the sweep would only
     *  free them when a GC happened to run; the case closes them itself in its {@code finally}. */
    private static final class Owned {
        private final List<INDArray> arrays = new ArrayList<>();

        INDArray track(INDArray array) {
            if (array != null) arrays.add(array);
            return array;
        }

        INDArray[] trackAll(INDArray[] all) {
            for (INDArray array : all) track(array);
            return all;
        }

        /** Closes everything tracked. {@code close()} already ignores views; {@code wasClosed()} skips an
         *  array that shares an already-released buffer (an op output aliasing a tracked input). */
        void closeAll() {
            RuntimeException failure = null;
            for (INDArray array : arrays) {
                try {
                    if (!array.wasClosed()) array.close();
                } catch (RuntimeException e) {
                    if (failure == null) failure = e; else failure.addSuppressed(e);
                }
            }
            arrays.clear();
            if (failure != null) throw failure;
        }
    }

    private static INDArray[] dupAll(Owned owned, INDArray[] arrays) {
        INDArray[] out = new INDArray[arrays.length];
        for (int i = 0; i < arrays.length; i++) out[i] = owned.track(arrays[i].dup());
        return out;
    }

    /**
     * Executes {@code op} and holds every produced output to the op's own shape function: the dtypes
     * {@code calculateOutputShape} declares for this same op instance and inputs, taken BEFORE exec
     * (the shape call runs on a throwaway context, so it leaves the op untouched). Exec must produce
     * exactly that many outputs, each at exactly its declared dtype; a convert-at-store or output-type
     * resolution that disagrees with the shape function is a native defect reported by name, and it
     * can never silently move a reference this suite derives from a produced dtype. A stateful op
     * starts from the shared generator seed immediately before the draw.
     */
    private static INDArray[] execHonoringShapeFunction(Case c, DynamicCustomOp op, Owned owned) {
        List<DataBuffer> declaredShapes = Nd4j.getExecutioner().calculateOutputShape(op);
        if (c.stateful) seedIteration(0);
        INDArray[] result = owned.trackAll(Nd4j.exec(op));
        String head = label("OUTPUT_DTYPE_DRIFT", c) + " row=" + c.rowName + ": exec of '" + op.opName()
                + "' does not honour its own shape function";
        assertEquals(declaredShapes.size(), result.length, head + ": the shape function declares "
                + declaredShapes.size() + " output(s), exec produced " + result.length);
        for (int i = 0; i < result.length; i++) {
            DataType declared = Shape.dataType(declaredShapes.get(i).asLong());
            assertEquals(declared, result[i].dataType(), head + ": output " + i + " is declared " + declared
                    + " by the shape function but exec produced " + result[i].dataType());
        }
        return result;
    }

    /** One eager execution at the case's own dtype. A stateful op starts from the shared generator seed
     *  ({@link KernelCatalogReference#seedIteration}) immediately before the draw -- the same state the
     *  graph-path reference starts from -- so every run of a stateful cell is repeatable. */
    private static INDArray[] execute(Case c, INDArray[] sample, Owned owned) {
        return execHonoringShapeFunction(c, buildEagerOpAtOutputDtype(c, dupAll(owned, sample)), owned);
    }

    /**
     * The RULED refusal for a string <-> numeric/BOOL cast (cast.cpp :72-73 at execute, the identical
     * check at :127 in the shape function). Refusing that pair is the cast op's CONTRACT, so for such
     * a cell the typed refusal IS the cell's pass: this asserts the refusal text is exactly the ruled
     * one and returns {@code true} so the caller ends the cell as passed.
     *
     * <p>It returns {@code false} for every other cell, and catches NOTHING for them: any other cast
     * pair that throws is a real error and stays one. The refusal is identified by the op's own name
     * ({@code cast}) and by exactly one side being a string type -- never by a category guess.
     */
    private static boolean assertRuledRefusalIfStringCrossCast(Case c, INDArray[] sample, Owned owned) {
        if (c.build == null || !"cast".equals(c.build.opName) || sample.length == 0) return false;
        // The cast's TARGET: the swept dtype only when the row's cell is the output. cast's row sweeps its INPUT
        // (cell=in:0) and names the target in its own "dtype" IArg, so there c.dtype is what is cast FROM.
        DataType target = drivesOutputDtype(c) ? c.dtype : null;
        if (target == null)
            for (IArgRow row : c.iArgs)
                if ("dtype".equalsIgnoreCase(row.name)) target = DataType.fromInt((int) row.defaultValue);
        if (target == null) return false;
        final boolean targetIsString = isStringDtype(target);
        final boolean inputIsString = isStringDtype(sample[0].dataType());
        if (targetIsString == inputIsString) return false;  // same class both sides: a legal cast

        final String ruled = "cast: a string array casts to a string type and a numeric/BOOL array to a "
                + "numeric/BOOL type";
        RuntimeException thrown = null;
        try {
            // dupAll: the refused op must not touch the caller's sample (the cell's later tiers reuse it).
            Nd4j.exec(buildEagerOpAtOutputDtype(c, dupAll(owned, sample)));
        } catch (RuntimeException e) {
            thrown = e;
        }
        String head = label("STRING_CROSS_CAST_NOT_REFUSED", c) + " row=" + c.rowName + ": cast "
                + sample[0].dataType() + " -> " + target
                + " crosses the string/numeric boundary, which the cast op REFUSES by contract";
        assertTrue(thrown != null, head + " but native executed it instead of refusing");
        // The exact ruled text, searched through the cause chain (ND4J wraps the native message).
        boolean ruledText = false;
        for (Throwable t = thrown; t != null && !ruledText; t = t.getCause()) {
            ruledText = t.getMessage() != null && t.getMessage().contains(ruled);
        }
        assertTrue(ruledText, head + " but the refusal text differs from the ruled one; got: " + thrown.getMessage());
        return true;
    }

    /** ADR-0203 section 4's message for the one ruled non-conversion class (string<->numeric), which every op's
     *  refusal of such a call carries. */
    private static final String RULED_STRING_NUMERIC_REFUSAL = "string and numeric types do not convert";

    /** True when {@code e} is the ruled string<->numeric refusal of a string cell: the cell's own dtype is a string
     *  type and the ruled message appears in the cause chain (ND4J wraps the native message). */
    private static boolean isRuledStringNumericRefusal(Case c, RuntimeException e) {
        if (!isStringDtype(c.dtype)) return false;
        for (Throwable t = e; t != null; t = t.getCause())
            if (t.getMessage() != null && t.getMessage().contains(RULED_STRING_NUMERIC_REFUSAL)) return true;
        return false;
    }

    /** For an output-cell row the produced output dtype must equal the swept dtype: the dtype was
     *  requested through the op's own native convention, so a different dtype means the op admits the
     *  dtype in its descriptor yet ignores the request -- a native defect, reported by name. */
    private static void assertOutputDtypeHonored(Case c, INDArray[] result) {
        if (!drivesOutputDtype(c)) return;
        assertEquals(c.dtype, result[0].dataType(),
                label("OUTPUT_DTYPE_IGNORED", c) + " row=" + c.rowName + ": the row's dtype cell is the OUTPUT, the "
                        + "requested dtype was passed through the op's native convention (D_ARG(0), the catalog "
                        + "'dtype' IArg, ggml_dequantize's outputDtype IArg enum, or T_ARG(0) for eye), but the "
                        + "native op produced " + result[0].dataType()
                        + " -- the descriptor admits this dtype but the op ignores the request (native defect)");
    }

    private static void assertDeterministic(Case c, INDArray[] a, INDArray[] b) {
        String head = label("NONDETERMINISTIC", c);
        assertEquals(a.length, b.length, head + ": output count not deterministic across two runs");
        for (int i = 0; i < a.length; i++) {
            assertEquals(a[i].dataType(), b[i].dataType(), head + ": output " + i + " dtype not deterministic");
            assertArrayEquals(a[i].shape(), b[i].shape(), head + ": output " + i + " shape not deterministic");
            DataType odt = a[i].dataType();
            if (isStringDtype(odt)) {
                assertEquals(a[i], b[i], head + ": output " + i + " string content not deterministic");
            } else {
                // Raw bytes, not INDArray#equals: equals() treats NaN != NaN, which would make an
                // op that legitimately (and deterministically) produces NaN fail this check.
                assertArrayEquals(a[i].dup().data().asBytes(), b[i].dup().data().asBytes(),
                        head + ": output " + i + " raw content not deterministic across two runs");
            }
        }
    }

    /** Graph-path reference: every output of the shared SameDiff
     *  {@link KernelCatalogReference#nativePrimitiveReferenceOutputs} against the eager result of the same index,
     *  through the shared tolerance dispatch at that output's own index. */
    private static void runGraphPathReference(Case c, INDArray[] sample, INDArray[] eagerResult, Owned owned) {
        INDArray[] reference = owned.trackAll(nativePrimitiveReferenceOutputs(c, dupAll(owned, sample), 0, true));
        String head = label("REFERENCE_PATH_MISMATCH", c) + " row=" + c.rowName + ": the SameDiff graph path "
                + "(DSP off, helpers off) disagrees with the eager Nd4j.exec path";
        assertEquals(eagerResult.length, reference.length, head + ": output count");
        if ("Switch".equals(c.rowName)) {
            int activeBranches = 0;
            for (int i = 0; i < reference.length; i++) {
                if (reference[i] == null) continue;
                activeBranches++;
                KernelCatalogComparison.assertOutputMatches(c, head + " for output " + i, sample, reference[i],
                        eagerResult[i], i);
            }
            assertEquals(1, activeBranches, head + ": Switch must activate exactly one branch");
            return;
        }
        for (int i = 0; i < reference.length; i++) {
            KernelCatalogComparison.assertOutputMatches(c, head + " for output " + i, sample, reference[i],
                    eagerResult[i], i);
        }
    }

    /** Ladder tier: widen the dtype-cell input exactly (or, for an output cell, request the wide output
     *  dtype with identical inputs), re-run, round back down, compare through the shared tolerance
     *  dispatch -- never a bespoke ULP/epsilon invented here. */
    private static void runLadderComparison(Case c, INDArray[] narrowSample, INDArray[] narrowResult, Owned owned) {
        runLadderComparison(c, narrowSample, narrowResult, owned, false);
    }

    private static void runLadderComparison(Case c, INDArray[] narrowSample, INDArray[] narrowResult, Owned owned,
                                            boolean finiteArithmeticProven) {
        boolean outputCell = drivesOutputDtype(c);
        DataType wideDtype = c.wideDtype;
        WideRun wide = runWide(c, wideDtype, narrowSample, narrowResult.length, owned);
        INDArray[] wideResult = wide.result;
        int narrowed = firstNarrowedOutput(narrowResult, wideResult);
        if (narrowed >= 0 && !outputCell && !sameNumericClass(c.dtype, narrowResult[narrowed].dataType())) {
            // An output of ANOTHER numeric class than the cell, which the in-class sibling narrows: the quantized
            // pair contract (convolution_output_type.h: INT8 x INT8 -> FLOAT32, while INT16 x INT16 stays INT16).
            // The sibling then comes from that output's class -- its widest admitted dtype that exactly covers the
            // cell dtype (DOUBLE for an INT8 cell) -- so the same values, cast losslessly, reach an output covering
            // the narrow one. A cell whose output class differs but does not narrow (argmax FLOAT -> LONG) keeps
            // its in-class sibling.
            DataType outputDtype = narrowResult[narrowed].dataType();
            DataType sibling = widestAdmittedCovering(outputDtype, c.dtype, c.admittedMask);
            if (sibling == null) {
                System.out.println(label("LADDER_CONTRACT_ONLY", c) + " row=" + c.rowName + ": output " + narrowed
                        + " is " + outputDtype + " but " + wideResult[narrowed].dataType() + " at the in-class "
                        + wideDtype + " sibling, and no admitted " + outputDtype + "-class dtype covers " + c.dtype
                        + "; judged by determinism");
                assertDeterministic(c, narrowResult, execute(c, narrowSample, owned));
                return;
            }
            wideDtype = sibling;
            wide = runWide(c, wideDtype, narrowSample, narrowResult.length, owned);
            wideResult = wide.result;
        }
        List<String> declaredDivergences = new ArrayList<>();
        for (int i = 0; i < narrowResult.length; i++) {
            // The rounded-down reference takes the dtype native's NARROW run actually produced, per
            // output -- NOT the swept dtype. A row's native output dtype legitimately differs from
            // its swept input dtype (argmax -> LONG, boolean_and -> BOOL, Log1p INT -> FLOAT, a
            // segment_sum_bp output that is an INT shape), and the wide re-run produces that same
            // native output dtype; casting it to c.dtype would compare two arrays of DIFFERENT
            // dtypes, which assertOutputMatches cannot do value-wise. The swept-dtype obligation
            // itself is checked exactly where it applies: assertOutputDtypeHonored above (an OUTPUT
            // cell's output must EQUAL the swept dtype, javadoc "Output-dtype cells"). The produced
            // dtype is not taken on trust: both runs went through execHonoringShapeFunction, so each
            // equals what the op's own shape function declares (OUTPUT_DTYPE_DRIFT), and the wide
            // run's output must cover the narrow run's (LADDER_NARROWED) before the round-down.
            DataType nativeOutputDtype = narrowResult[i].dataType();
            DataType wideOutputDtype = wideResult[i].dataType();
            assertTrue(neverNarrower(nativeOutputDtype, wideOutputDtype), label("LADDER_NARROWED", c) + " row="
                    + c.rowName + ": output " + i + " is " + nativeOutputDtype + " at the narrow " + c.dtype
                    + " run but " + wideOutputDtype + " at the " + wideDtype + "-"
                    + (outputCell ? "requested" : "widened") + " run; widening a run never narrows its output");
            INDArray roundedDown = excludeDeclaredDivergences(c, i, narrowSample, narrowResult[i],
                    roundDown(c, i, wideResult[i], narrowResult[i], owned), owned, declaredDivergences);
            String context = label("LADDER_MISMATCH", c) + " output " + i + " disagrees between native " + c.dtype
                    + " (output " + nativeOutputDtype + ") and a " + wideDtype + "-"
                    + (outputCell ? "requested" : "widened") + "-then-rounded-down reference";
            if (nativeOutputDtype.isFPType() && !KernelCatalogComparison.identicalElements(roundedDown, narrowResult[i])) {
                // ADR-0203 section 9: a floating narrow run that differs from the wide run rounded down is judged by
                // the two calls' precision envelopes, the exact value lying in both. A call either envelope declines
                // keeps the comparison below, the decline named in its failure (ruling af3fc72d (iii)).
                String declined = KernelCatalogComparison.assertLadderWithinPrecisionEnvelope(c, context,
                        buildEagerOpAtOutputDtype(c, dupAll(owned, narrowSample)), narrowResult[i],
                        buildEagerOpAtOutputDtype(wide.wideCase, dupAll(owned, wide.sample)), wideResult[i],
                        roundedDown, i, finiteArithmeticProven);
                if (declined == null) continue;
                context = context + " [ladder precision envelope: " + declined + "]";
            }
            // expected is the wide-rounded reference, actual is native's own narrow run: label them so.
            KernelCatalogComparison.assertOutputMatches(c, context, narrowSample, roundedDown,
                    KernelCatalogComparison.ExpectedSide.LADDER_REFERENCE, narrowResult[i], i);
        }
        if (!declaredDivergences.isEmpty()) {
            // Every other element agreed above; the declared ones were excluded, never passed silently: the narrow
            // run is held to determinism on them and the cell names each ruling.
            assertDeterministic(c, narrowResult, execute(c, narrowSample, owned));
            System.out.println(label("LADDER_DECLARED_DIVERGENCE", c) + " row=" + c.rowName + ": "
                    + String.join("; ", declaredDivergences));
        }
    }

    /** The ladder's wide run at {@code wideDtype}: every operand the row's own recipe types from the swept dtype
     *  widens with the cell (operandFor at the wide dtype says which; a stated, literal-int or index operand keeps
     *  its type), the narrow values cast exactly, so it is the SAME call one dtype wider -- never a mixed-dtype
     *  call (a DOUBLE matrix_set_diag input with a FLOAT diagonal) whose garbage would be reported as the narrow
     *  run's mismatch. An output cell keeps identical inputs and requests the wide output dtype. */
    /** The ladder's wide run: the case at the wide dtype, the operands it ran on and its outputs. */
    private static final class WideRun {
        final Case wideCase;
        final INDArray[] sample;
        final INDArray[] result;

        WideRun(Case wideCase, INDArray[] sample, INDArray[] result) {
            this.wideCase = wideCase;
            this.sample = sample;
            this.result = result;
        }
    }

    private static WideRun runWide(Case c, DataType wideDtype, INDArray[] narrowSample, int narrowOutputs,
                                   Owned owned) {
        boolean outputCell = drivesOutputDtype(c);
        Case wideCase = c.asDtype(wideDtype);
        INDArray[] wideSample = new INDArray[narrowSample.length];
        for (int i = 0; i < narrowSample.length; i++) {
            DataType narrowType = narrowSample[i].dataType();
            DataType wideType = outputCell ? narrowType : owned.track(operandFor(wideCase, i, 0)).dataType();
            assertTrue(neverNarrower(narrowType, wideType), label("LADDER_NARROWED", c) + " row=" + c.rowName
                    + ": operand " + i + " is " + narrowType + " at " + c.dtype + " but " + wideType + " at "
                    + wideDtype + "; the wide run never narrows an operand");
            wideSample[i] = wideType == narrowType ? narrowSample[i] : owned.track(narrowSample[i].castTo(wideType));
        }
        INDArray[] wideResult = execHonoringShapeFunction(wideCase,
                buildEagerOpAtOutputDtype(wideCase, dupAll(owned, wideSample)), owned);
        assertEquals(narrowOutputs, wideResult.length,
                label("LADDER_MISMATCH", c) + ": output count differs when " + (outputCell ? "the output dtype is "
                        + "requested as " : "the dtype-cell input is widened to ") + wideDtype);
        assertOutputDtypeHonored(wideCase, wideResult);
        return new WideRun(wideCase, wideSample, wideResult);
    }

    /**
     * {@code roundedDown} with every element a row-declared ladder divergence covers (COVERAGE_BUILD_LADDER_DIVERGENCE)
     * taken from native's own narrow run instead, so the comparison judges every OTHER element: an element of the
     * declared input equal to the declared pole, at a narrow output dtype the declaration names. A declaration is
     * elementwise (the input and the output hold one element per position), so a length mismatch fails rather than
     * guessing a mapping. Each exclusion is recorded in {@code declared} with its ruling; the caller then holds the
     * narrow run to determinism.
     */
    private static INDArray excludeDeclaredDivergences(Case c, int output, INDArray[] narrowSample, INDArray narrow,
                                                       INDArray roundedDown, Owned owned, List<String> declared) {
        INDArray result = roundedDown;
        for (LadderDivergence d : c.ladderDivergences) {
            if (!d.dtypes.contains(narrow.dataType())) continue;
            assertTrue(d.input < narrowSample.length, label("LADDER_DIVERGENCE_INPUT", c) + " row=" + c.rowName
                    + ": the declared divergence names input " + d.input + " but the call has "
                    + narrowSample.length + " input(s)");
            INDArray in = narrowSample[d.input];
            assertEquals(in.length(), narrow.length(), label("LADDER_DIVERGENCE_INPUT", c) + " row=" + c.rowName
                    + ": the declared divergence is elementwise, but input " + d.input + " has " + in.length()
                    + " element(s) and output " + output + " has " + narrow.length());
            double[] x = owned.track(in.dup('c')).data().asDouble();
            DataBuffer nativeValues = owned.track(narrow.dup('c')).data();
            INDArray replaced = owned.track(result.dup('c'));
            DataBuffer replacedValues = replaced.data();
            int excluded = 0;
            for (int k = 0; k < x.length; k++) {
                if (x[k] != d.pole) continue;
                replacedValues.put(k, nativeValues.getDouble(k));
                excluded++;
            }
            if (excluded == 0) continue;
            result = replaced;
            declared.add("output " + output + " input=" + d.input + " pole=" + d.pole + " elements=" + excluded
                    + " ruling=" + d.ruling);
        }
        return result;
    }

    /** The first output index whose wide dtype does not cover the narrow run's, or -1. */
    private static int firstNarrowedOutput(INDArray[] narrowResult, INDArray[] wideResult) {
        for (int i = 0; i < narrowResult.length; i++)
            if (!neverNarrower(narrowResult[i].dataType(), wideResult[i].dataType())) return i;
        return -1;
    }

    /**
     * {@code wide} rounded down to {@code narrow}'s dtype. An integral narrow output whose wide value lies outside the
     * narrow range follows the row's declared integer-overflow contract (COVERAGE_BUILD_INT_OVERFLOW): SATURATE
     * clamps to [min, max] (sd_cast's rule); MODULAR keeps the wide value's low bits(narrow) in two's complement
     * (ring arithmetic modulo 2^bits commutes with that truncation, whether or not either run wrapped, so the
     * comparison stays exact). A WRAP row's integral cells never reach the ladder (CONTRACT_ONLY), so
     * WRAP here (an integral output of a non-integral cell) and an undeclared row both fail closed. Every in-range
     * value casts exactly, as before.
     */
    private static INDArray roundDown(Case c, int output, INDArray wide, INDArray narrow, Owned owned) {
        DataType narrowType = narrow.dataType();
        DataType wideType = wide.dataType();
        if (!narrowType.isIntType() || !wideType.isIntType() || narrowType.width() >= 8)
            return owned.track(wide.castTo(narrowType));
        long min = integralMin(narrowType);
        long max = integralMax(narrowType);
        boolean wideUnsigned = isUnsignedIntegral(wideType);
        long[] w = wide.dup('c').data().asLong();
        long[] r = new long[w.length];
        for (int k = 0; k < w.length; k++) {
            long v = w[k];
            boolean above = wideUnsigned ? Long.compareUnsigned(v, max) > 0 : v > max;
            boolean below = !wideUnsigned && v < min;
            if (!above && !below) {
                r[k] = v;
                continue;
            }
            String value = wideUnsigned ? Long.toUnsignedString(v) : Long.toString(v);
            if ("SATURATE".equals(c.integerOverflow)) {
                r[k] = above ? max : min;
            } else if ("MODULAR".equals(c.integerOverflow)) {
                r[k] = lowBits(v, narrowType);
            } else {
                fail(label(c.integerOverflow == null ? "LADDER_OVERFLOW_UNDECLARED" : "LADDER_OVERFLOW_UNMODELLED", c)
                        + " row=" + c.rowName + ": output " + output + "[" + k + "] is " + value + " at the "
                        + wideType + " run, outside " + narrowType + "'s range, and the row declares "
                        + (c.integerOverflow == null ? "no integer-overflow contract"
                                : "integerOverflow=" + c.integerOverflow + ", which a widened run does not model")
                        + " (KernelSpec::integerOverflow, COVERAGE_BUILD_INT_OVERFLOW)");
            }
        }
        return owned.track(Nd4j.createFromArray(r).reshape('c', wide.shape()).castTo(narrowType));
    }

    /**
     * {@code v}'s two's-complement residue modulo 2^bits(type), as a value of {@code type}: its low bits(type) bits,
     * sign-extended for a signed type. Exact for any 64-bit pattern, signed or unsigned, so the cast that follows is
     * in range.
     */
    private static long lowBits(long v, DataType type) {
        int bits = type.width() * 8;
        long low = v & ((1L << bits) - 1);
        return !isUnsignedIntegral(type) && low >= (1L << (bits - 1)) ? low - (1L << bits) : low;
    }

    private static boolean isUnsignedIntegral(DataType type) {
        return type == DataType.UBYTE || type == DataType.UINT16 || type == DataType.UINT32 || type == DataType.UINT64;
    }

    /** The least value of an integral storage type of at most 32 bits. */
    private static long integralMin(DataType type) {
        switch (type) {
            case BYTE: return Byte.MIN_VALUE;
            case SHORT: return Short.MIN_VALUE;
            case INT: return Integer.MIN_VALUE;
            case UBYTE:
            case UINT16:
            case UINT32: return 0L;
            default: throw new IllegalArgumentException("no narrow integral range for " + type);
        }
    }

    /** The greatest value of an integral storage type of at most 32 bits. */
    private static long integralMax(DataType type) {
        switch (type) {
            case BYTE: return Byte.MAX_VALUE;
            case SHORT: return Short.MAX_VALUE;
            case INT: return Integer.MAX_VALUE;
            case UBYTE: return 0xFFL;
            case UINT16: return 0xFFFFL;
            case UINT32: return 0xFFFFFFFFL;
            default: throw new IllegalArgumentException("no narrow integral range for " + type);
        }
    }

    @ParameterizedTest(name = "{0}")
    @MethodSource("casesStream")
    void nativeDeclarableDtypeSweep(Case c) {
        // Named before any native call: a native abort kills the fork with no JUnit record of the case.
        System.out.println("NativeDeclarableDtypeSweepTest case: " + c);
        if (c.missingRow) {
            fail("NO_KERNELSPEC_ROW: declarable/" + c.primaryOpName + " dtype=" + c.dtype + " -- identity '"
                    + c.identityKey + "' has no KernelSpec row at all, so no construction recipe exists for it "
                    + "yet; registering one is required before this cell can ever run. This is a coverage "
                    + "defect, never a skip.");
        }
        assertTrue(c.build != null, label("CATALOG_DRIFT", c) + " row=" + c.rowName + ": the KernelSpec row is "
                + "named by COVERAGE_NATIVE but has no COVERAGE_BUILD entry -- catalog drift between the "
                + "COVERAGE_NATIVE and COVERAGE_BUILD report sections.");
        assertFalse(needsBuilderUnrescued(c.build),
                label("NEEDS_BUILDER", c) + " row=" + c.rowName + " (op=" + c.build.opName + ", identity="
                        + c.build.identityKind + ") -- " + c.build.reason + "; missing " + missingBuilderKind(c.build));

        boolean previousHelpers = Nd4j.getEnvironment().helpersAllowed();
        Nd4j.getEnvironment().allowHelpers(false);
        final Owned owned = new Owned();
        try {
            INDArray[] sample = owned.trackAll(sampleInputsFor(c, 0));

            // A string <-> numeric cast cell PASSES on its ruled refusal (the refusal is the contract).
            if (assertRuledRefusalIfStringCrossCast(c, sample, owned)) return;

            INDArray[] firstResult;
            try {
                firstResult = execute(c, sample, owned);
            } catch (RuntimeException e) {
                // A string cell PASSES on ADR-0203 section 4's ruled refusal: string<->numeric is the one
                // non-conversion class, and its message names the crossing. Any other refusal, and any refusal of a
                // non-string cell, stays the error it is.
                if (!isRuledStringNumericRefusal(c, e)) throw e;
                System.out.println(label("STRING_NUMERIC_REFUSED", c) + " row=" + c.rowName
                        + ": the ruled string<->numeric refusal (ADR-0203 section 4)");
                return;
            }
            assertTrue(firstResult.length > 0, label("NO_OUTPUTS", c) + " row=" + c.rowName + ": op produced no outputs");
            assertOutputDtypeHonored(c, firstResult);

            if (c.referenceCovered) runGraphPathReference(c, sample, firstResult, owned);

            if (c.tier == Tier.LADDER) {
                if (c.dtype.isFPType() && aggregatesManyElements(c)) {
                    INDArray[] finiteSample = owned.trackAll(sampleInputsFor(c, 1));
                    INDArray[] finiteResult = execute(c, finiteSample, owned);
                    assertEquals(firstResult.length, finiteResult.length,
                            label("LADDER_ARITHMETIC_OUTPUT_COUNT", c) + " row=" + c.rowName);
                    assertOutputDtypeHonored(c, finiteResult);
                    if (c.referenceCovered) runGraphPathReference(c, finiteSample, finiteResult, owned);
                    runLadderComparison(c, finiteSample, finiteResult, owned, false);
                    runLadderComparison(c, sample, firstResult, owned, true);
                    return;
                }
                runLadderComparison(c, sample, firstResult, owned, false);
                return;
            }

            // CONTRACT_ONLY: no safe wider sibling, a stateful op, or a WRAP row's integral cell (contractOnlyReason),
            // so the evidence is "re-run deterministically", never a guessed tolerance.
            System.out.println(label("LADDER_CONTRACT_ONLY", c) + " row=" + c.rowName + ": " + c.contractOnlyReason
                    + "; judged by determinism");
            assertDeterministic(c, firstResult, execute(c, sample, owned));
        } finally {
            try {
                owned.closeAll();
            } finally {
                Nd4j.getEnvironment().allowHelpers(previousHelpers);
            }
        }
    }

    private static void printWorklist(String tag, Map<String, Integer> cellsByOp) {
        for (Map.Entry<String, Integer> e : cellsByOp.entrySet()) {
            System.out.println(tag + " declarable/" + e.getKey() + " cells=" + e.getValue());
        }
    }

    /** Never gated, never silently dropped: every NEEDS_BUILDER row still produces a {@code Case}
     *  and a tier count for both buildable tiers, visible in this summary before any failure. The
     *  per-op {@code NATIVE_SWEEP_*} lines are the roll-up of the {@code <CLASS>: declarable/<op>}
     *  failures the parameterized cases will report, one line per op. */
    @Test
    void reportCaseGenerationAndTierBreakdown() {
        List<Case> cases = casesStream().collect(Collectors.toList());
        assertFalse(cases.isEmpty(), "No native declarable dtype-sweep cases generated");
        int ladder = 0, contractOnly = 0, missingRow = 0, needsBuilder = 0, catalogDrift = 0;
        int outputDriven = 0, stateful = 0, referenceCovered = 0;
        Map<String, Integer> noRowOps = new TreeMap<>();
        Map<String, Integer> needsBuilderOps = new TreeMap<>();
        Map<String, Integer> outputDrivenOps = new TreeMap<>();
        for (Case c : cases) {
            if (c.missingRow) { missingRow++; noRowOps.merge(c.primaryOpName, 1, Integer::sum); continue; }
            if (c.build == null) { catalogDrift++; continue; }
            if (needsBuilderUnrescued(c.build)) {
                needsBuilder++;
                needsBuilderOps.merge(c.primaryOpName, 1, Integer::sum);
                continue;
            }
            if (c.tier == Tier.LADDER) ladder++; else contractOnly++;
            if (drivesOutputDtype(c)) { outputDriven++; outputDrivenOps.merge(c.primaryOpName, 1, Integer::sum); }
            if (c.stateful) stateful++;
            if (c.referenceCovered) referenceCovered++;
        }
        System.out.println("NativeDeclarableDtypeSweepTest case-generation summary.\n"
                + "Total (identity, dtype) cells: " + cases.size() + "\n"
                + "  ladder-verified (independent wider-dtype reference): " + ladder + "\n"
                + "  contract-only (shape/dtype/determinism only): " + contractOnly + "\n"
                + "  of the buildable cells: output-dtype-driven " + outputDriven + ", stateful " + stateful
                + ", graph-path-reference-covered " + referenceCovered + "\n"
                + "  NO_KERNELSPEC_ROW cells (worklist, " + noRowOps.size() + " ops): " + missingRow + "\n"
                + "  NEEDS_BUILDER cells (worklist, " + needsBuilderOps.size() + " ops): " + needsBuilder + "\n"
                + "  CATALOG_DRIFT cells (worklist): " + catalogDrift);
        printWorklist("NATIVE_SWEEP_NO_KERNELSPEC_ROW", noRowOps);
        printWorklist("NATIVE_SWEEP_NEEDS_BUILDER", needsBuilderOps);
        printWorklist("NATIVE_SWEEP_OUTPUT_DTYPE_DRIVEN", outputDrivenOps);
    }
}
