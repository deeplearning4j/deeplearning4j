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
package org.eclipse.deeplearning4j.nd4j.linalg.mixed;

import org.eclipse.deeplearning4j.nd4j.autodiff.samediff.KernelCatalogComparison;
import org.eclipse.deeplearning4j.nd4j.autodiff.samediff.SharedCatalogReport;
import org.eclipse.deeplearning4j.nd4j.autodiff.samediff.VendorEdgeContract;
import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.parallel.Isolated;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.api.ops.contract.KernelSpecContract;
import org.nd4j.linalg.api.ops.contract.OpSignature;
import org.nd4j.linalg.factory.Environment;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.indexing.NDArrayIndex;

import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.EnumSet;
import java.util.HashMap;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.TreeMap;
import java.util.TreeSet;
import java.util.regex.Matcher;
import java.util.regex.Pattern;
import java.util.stream.Stream;

import static org.eclipse.deeplearning4j.nd4j.autodiff.samediff.KernelCatalogConstruction.*;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assertions.fail;

/**
 * ONE catalog-driven suite, over every compiled-in {@link DerivedDelegationHelper}-bridged vendor
 * (oneDNN, ARM Compute, Accelerate, MPS, cuDNN, cuSOLVER, MIOpen), proving the NATIVE op and that
 * vendor's eager {@code PlatformHelper} delegation agree -- instead of the hand-written per-vendor
 * row lists {@code *DerivedDelegationParityTest}/{@code OneDnnHelperParityTest} already maintain.
 *
 * <p><b>Case source.</b> the scoped delegation census ({@code kernelSpecDelegationCensusReport()})
 * {@code COVERAGE_DELEGATION_EAGER_DTYPE <device> <engine> <row> <dtype>} lines (added alongside
 * this class; see {@code DerivedDelegationHelper.{h,cpp}}/{@code KernelLaneCoverage.cpp}): one line
 * per (vendor device, row, dtype) admission that vendor's own {@code ProgramApiMapping} table
 * ACTUALLY resolves -- not every dtype a row declares, only the ones that resolve. Both those lines
 * and the pre-existing {@code COVERAGE_DELEGATION_EAGER <device> <engine> <row> DERIVED|HAND_WRITTEN}
 * line are populated by the SAME {@code recordCensus} call during
 * {@code registerDerivedDelegationHelpers}: a (device, row, dtype) cell is listed when that vendor's
 * {@code ProgramApiMapping} resolves it, whatever the accuracy of the vendor kernel. A vendor kernel
 * that is not correctly rounded (oneDNN's elu/softplus forward, etc., see {@link OneDnnHelperParityTest})
 * is listed like any other row and becomes a case here. Each case is held to the comparison
 * {@link KernelCatalogComparison} applies to its row; this class adds no tolerance of its own.
 *
 * <p><b>Op construction.</b> Shares ONE catalog-row construction recipe with
 * {@code KernelSpecLaneRowParityTest} -- both consume the same {@code COVERAGE_BUILD}/
 * {@code COVERAGE_BUILD_SCALAR}/{@code COVERAGE_BUILD_IARG}/{@code COVERAGE_BUILD_LITERAL_INT}/
 * {@code COVERAGE_BUILD_INDEXMOVEMENT}/{@code COVERAGE_BUILD_ALIGNMENT}/{@code COVERAGE_BUILD_MATMUL}/
 * {@code COVERAGE_BUILD_SAMPLE_*} report lines through
 * {@link org.eclipse.deeplearning4j.nd4j.autodiff.samediff.KernelCatalogConstruction}, which parses
 * them into the {@code BuildRow}/{@code CatalogRow} data model and builds each row's real per-operand
 * sample inputs/tArgs/iArgs/bArgs/sArgs ({@code sampleInputsFor}/{@code buildEagerOp}) -- the exact
 * literal-int/matmul/index-movement/alignment/sample-args conventions a row declares, not a plain
 * [3, 4] tensor per input. This suite builds an EAGER {@link DynamicCustomOp} directly, not a
 * {@code SameDiff} graph: it exercises {@code DeclarableOp::execute}'s {@code PlatformHelper}
 * dispatch (ADR-0163), never a DSP-compiled graph lane. Catalog drift (a delegated census row
 * missing a {@code COVERAGE_BUILD} entry) fails {@code loadCatalog()} immediately; rows the shared
 * recipe itself cannot construct eagerly ({@code NEEDS_BUILDER}, or zero declared inputs) are
 * statically filtered in {@code loadCatalog()} with a counted, reported exclusion summary and a
 * nonzero-cases assertion (no {@code assumeTrue}).
 *
 * <p><b>Admission proof.</b> {@link HelperEngineTiming} (native op-timing's trailing
 * {@code HelperEngines} column), exactly like every {@code *DerivedDelegationParityTest}: "the
 * vendor's helper replaced the native body" is never inferred from output agreement alone (a row
 * whose mapping never resolved and that simply ran native twice would otherwise look identical to a
 * working delegation).
 */
@Isolated
public class DelegationCatalogParityTest {

    // ── (device, disable-name, HelperEngineTiming label) for every eager delegation vendor ────────
    // device: DeviceProfile::engine, the exact string each vendor's deferred provider sets (verified
    // by reading ops/declarable/platform/{mkldnn,armcompute,accelerate,mps,cudnn,cusolver,miopen}/*).
    // disableName: a samediff::EngineNames.h spelling accepted by Environment#setDisabledHelperEngines
    // / reported by Environment#compiledInHelperEngines (ADR-0163). cuDNN and cuSOLVER both disable
    // ENGINE_CUDA (ADR-0163's documented coupling); MIOpen disables ENGINE_ZLUDA_AMD.
    private static final class VendorEngine {
        final String device;
        final String disableName;
        final String timingLabel;

        VendorEngine(String device, String disableName, String timingLabel) {
            this.device = device;
            this.disableName = disableName;
            this.timingLabel = timingLabel;
        }
    }

    private static final List<VendorEngine> VENDOR_ENGINES = Arrays.asList(
            new VendorEngine("oneDNN", "onednn", HelperEngineTiming.ONEDNN),
            new VendorEngine("acl", "acl", HelperEngineTiming.ARM),
            new VendorEngine("Accelerate", "accelerate", HelperEngineTiming.ACCELERATE),
            new VendorEngine("MPS", "mps", HelperEngineTiming.MPS),
            new VendorEngine("cudnn_delegation_eager", "cuda", HelperEngineTiming.CUDA),
            new VendorEngine("cusolver_delegation_eager", "cuda", HelperEngineTiming.CUDA),
            new VendorEngine("miopen_delegation_eager", "zluda_amd", HelperEngineTiming.ZLUDA_AMD));

    // ── Report parsing: only the delegation census lines are specific to this class. The
    //    COVERAGE_BUILD*/CatalogRow construction model is the SHARED recipe
    //    (KernelCatalogConstruction, imported statically above) -- never a local copy. ────────────

    private static final Pattern DELEGATION_DTYPE_ROW = Pattern.compile(
            "^COVERAGE_DELEGATION_EAGER_DTYPE (\\S+) (\\S+) (\\S+) (\\S+)$", Pattern.MULTILINE);

    private static final Pattern DELEGATION_FORM_ROW = Pattern.compile(
            "^COVERAGE_DELEGATION_EAGER_FORM (\\S+) (\\S+) (\\S+) (\\S+) (.+)$", Pattern.MULTILINE);

    private static final Pattern DELEGATION_DECLINE_LINE = Pattern.compile(
            "^COVERAGE_DELEGATION_DECLINE (\\S+) (\\S+) (\\S+) count=(\\d+) (.*)$", Pattern.MULTILINE);

    /** The live {@link DerivedDelegationHelper}'s latest admission decline for {@code (device, row)},
     *  read from the catalog report's {@code COVERAGE_DELEGATION_DECLINE} lines
     *  ({@code DerivedDelegationHelper.h}'s {@code delegationLastDeclines}): {@code "count=N reason"},
     *  or {@code "none recorded"} when that helper never declined {@code row} on {@code device}. Used
     *  only to NAME the live answer in a census/live disagreement failure below -- never to decide
     *  whether one exists. */
    private static String lastDeclineReason(String device, String row) {
        Matcher decline = DELEGATION_DECLINE_LINE.matcher(Nd4j.getNativeOps().kernelSpecDelegationCensusReport());
        while (decline.find()) {
            if (decline.group(1).equals(device) && decline.group(3).equals(row)) {
                return "count=" + decline.group(4) + " " + decline.group(5);
            }
        }
        return "none recorded";
    }

    private static Map<String, BuildRow> buildRows;
    private static Map<String, List<ScalarRow>> rowScalars;
    private static Map<String, List<IArgRow>> rowIArgs;
    private static Map<String, List<LiteralIntRow>> rowLiteralInts;
    private static Map<String, IndexMovementRow> rowIndexMovements;
    private static Map<String, List<AlignmentRow>> rowAlignments;
    private static Map<String, MatmulRow> rowMatmuls;
    private static Map<String, SampleArgs> rowSamples;
    private static Map<String, String> delegationProbeForms;
    private static List<Arguments> cases;

    private static final class CandidateCase {
        final VendorEngine vendor;
        final String row;
        final DataType dtype;

        CandidateCase(VendorEngine vendor, String row, DataType dtype) {
            this.vendor = vendor;
            this.row = row;
            this.dtype = dtype;
        }
    }

    @BeforeAll
    static void loadCatalog() {
        // censusUniverseByRow and the census checks read KernelSpecContract's whole census (allCoverageCells,
        // admits): installed from the batch's shared file when it is set, before any read, so this JVM never sweeps
        // it again (ADR-0202 Decision 6); native at first use otherwise.
        SharedCatalogReport.useSharedCoverageCensus();
        // Read COVERAGE_DELEGATION_EAGER_DTYPE from the scoped delegation census (no full-catalog lane sweep, matching
        // delegationCensusStaysInsideTheKernelSpecContract and lastDeclineReason), so an unrelated lane-sweep error
        // cannot silently empty the parameterized case source.
        String delegationReport = Nd4j.getNativeOps().kernelSpecDelegationCensusReport();
        assertNotNull(delegationReport, "kernelSpecDelegationCensusReport returned null");
        assertFalse(delegationReport.startsWith("DELEGATION_CENSUS_ERROR"),
                "delegation census failed: " + delegationReport);

        Set<String> compiledIn = compiledInHelperEngineNames();
        delegationProbeForms = new HashMap<>();
        Matcher fm = DELEGATION_FORM_ROW.matcher(delegationReport);
        while (fm.find()) {
            DataType formDtype = dtypeFromCode(fm.group(4));
            if (formDtype == null) continue;
            delegationProbeForms.put(fm.group(1) + "/" + fm.group(3) + "/" + formDtype, fm.group(5).trim());
        }
        List<CandidateCase> candidates = new ArrayList<>();
        String firstDelegatedRow = null;
        Matcher m = DELEGATION_DTYPE_ROW.matcher(delegationReport);
        while (m.find()) {
            String device = m.group(1);
            String row = m.group(3);
            DataType dtype = dtypeFromCode(m.group(4));
            if (dtype == null) continue;
            for (VendorEngine vendor : VENDOR_ENGINES) {
                if (!vendor.device.equals(device)) continue;
                if (!compiledIn.contains(vendor.disableName)) continue;
                if (firstDelegatedRow == null) firstDelegatedRow = row;
                candidates.add(new CandidateCase(vendor, row, dtype));
            }
        }
        assertFalse(candidates.isEmpty(),
                "DelegationCatalogParityTest: no eager delegation cases resolved for compiledIn=" + compiledIn
                        + " from kernelSpecDelegationCensusReport()");

        // Load the full COVERAGE_BUILD* recipe table via a 1-row scoped sweep (formatKernelBuildCoverageReport()
        // renders every row's COVERAGE_BUILD* lines without paying for a full-catalog lane sweep).
        String buildReport = Nd4j.getNativeOps().kernelSpecRowSweepReport(firstDelegatedRow);
        assertNotNull(buildReport, "kernelSpecRowSweepReport returned null");
        assertFalse(buildReport.startsWith("ROW_SWEEP_ERROR"), "row sweep failed: " + buildReport);
        buildRows = parseBuildRows(buildReport);
        rowScalars = parseBuildScalars(buildReport);
        rowIArgs = parseBuildIArgs(buildReport);
        rowLiteralInts = parseBuildLiteralInts(buildReport);
        rowIndexMovements = parseIndexMovement(buildReport);
        rowAlignments = parseAlignments(buildReport);
        rowMatmuls = parseMatmulRows(buildReport);
        rowSamples = parseSampleArgs(buildReport);

        Set<String> missingBuildRows = new TreeSet<>();
        Map<String, String> excludedNeedsBuilderRows = new TreeMap<>();
        int excludedNeedsBuilderCells = 0;
        Set<String> excludedZeroInputRows = new TreeSet<>();
        int excludedZeroInputCells = 0;
        List<Arguments> built = new ArrayList<>();
        for (CandidateCase c : candidates) {
            BuildRow build = buildRows.get(c.row);
            if (build == null) {
                missingBuildRows.add(c.row);
                continue;
            }
            if (!"GENERIC".equals(build.verdict)) {
                excludedNeedsBuilderRows.putIfAbsent(c.row, build.reason);
                excludedNeedsBuilderCells++;
                continue;
            }
            CatalogRow catalogRow = catalogRowFor(c.vendor.device, c.row, c.dtype, build);
            if (numInputsFor(catalogRow) <= 0) {
                excludedZeroInputRows.add(c.row);
                excludedZeroInputCells++;
                continue;
            }
            built.add(Arguments.of(c.vendor.device, c.vendor.disableName, c.vendor.timingLabel, c.row, c.dtype));
        }

        assertTrue(missingBuildRows.isEmpty(),
                "DelegationCatalogParityTest: catalog drift between COVERAGE_DELEGATION_EAGER_DTYPE and "
                        + "COVERAGE_BUILD -- delegated rows missing COVERAGE_BUILD entries: " + missingBuildRows);
        System.out.printf(
                "DelegationCatalogParityTest: %d executable cases (candidates=%d, excluded NEEDS_BUILDER=%d cells "
                        + "across %d rows %s, excluded zero-input=%d cells across %d rows %s)%n",
                built.size(), candidates.size(), excludedNeedsBuilderCells, excludedNeedsBuilderRows.size(),
                excludedNeedsBuilderRows, excludedZeroInputCells, excludedZeroInputRows.size(), excludedZeroInputRows);
        assertFalse(built.isEmpty(),
                "DelegationCatalogParityTest: zero executable cases after filtering " + candidates.size()
                        + " census candidates (excluded NEEDS_BUILDER=" + excludedNeedsBuilderCells + " cells "
                        + excludedNeedsBuilderRows + ", zero-input=" + excludedZeroInputCells + " cells "
                        + excludedZeroInputRows + ")");
        cases = built;
    }

    static Stream<Arguments> cases() {
        return cases.stream();
    }

    private static Set<String> compiledInHelperEngineNames() {
        Set<String> names = new LinkedHashSet<>();
        String compiledIn = Nd4j.getEnvironment().compiledInHelperEngines();
        if (compiledIn != null) {
            for (String token : compiledIn.split(",")) {
                String trimmed = token.trim().toLowerCase();
                if (!trimmed.isEmpty()) names.add(trimmed);
            }
        }
        return names;
    }

    /** This case's construction-relevant catalog row, built through the SHARED recipe, as a
     *  {@link KernelCatalogComparison.DelegationCatalogRow} rather than a plain {@code CatalogRow}:
     *  {@code lane} stays {@code null} (this suite has no lane concept, same as before -- {@code
     *  CatalogRow}'s one lane-conditioned branch, OpenVINO's reduce_prod magnitude-bound shape
     *  override in {@code shapeFor}, simply never matches a {@code null} lane), but {@code
     *  vendorEngine} now carries {@code device} (this case's own {@code VendorEngine.device}, the
     *  exact {@code DeviceProfile::engine} string -- "oneDNN", "acl", ... -- every vendor's
     *  deferred provider registers) so {@link KernelCatalogComparison#assertOutputMatches} can key
     *  its declared-ULP/FMA-policy lookup by vendor instead of unconditionally falling through to
     *  {@code assertRawBitExact}. */
    private static CatalogRow catalogRowFor(String device, String row, DataType dtype, BuildRow build) {
        return new KernelCatalogComparison.DelegationCatalogRow(device, dtype, build,
                rowScalars.getOrDefault(row, Collections.emptyList()),
                rowIArgs.getOrDefault(row, Collections.emptyList()),
                rowLiteralInts.getOrDefault(row, Collections.emptyList()),
                rowIndexMovements.get(row),
                rowAlignments.getOrDefault(row, Collections.emptyList()),
                rowMatmuls.get(row),
                rowSamples.getOrDefault(row, SampleArgs.NONE));
    }

    // ── Fixture ──────────────────────────────────────────────────────────────────────────────────

    private String disabledBefore;

    @BeforeEach
    void captureDisabled() {
        disabledBefore = Nd4j.getEnvironment().disabledHelperEngines();
    }

    @AfterEach
    void restoreDisabled() {
        Nd4j.getEnvironment().setDisabledHelperEngines(disabledBefore == null ? "" : disabledBefore);
    }

    @ParameterizedTest(name = "{0}/{3}/{4}")
    @MethodSource("cases")
    void delegationMatchesNative(String device, String disableName, String timingLabel, String row, DataType dtype) {
        BuildRow build = buildRows.get(row);
        assertNotNull(build, row + ": missing COVERAGE_BUILD entry");
        CatalogRow catalogRow = catalogRowFor(device, row, dtype, build);

        Environment env = Nd4j.getEnvironment();

        // The SAME sample inputs feed both runs below (built once, at a fixed iteration, through the
        // shared deterministic recipe) -- otherwise a native-vs-helper mismatch could not be told
        // apart from the two runs simply having been fed different operands. When the census admitted
        // this (device, row, dtype) cell under a non-default registration probe form (COVERAGE_DELEGATION_EAGER_FORM,
        // e.g. one-element exponent for Pow or 2x integer-factor upscale for resize_nearest_neighbor), apply
        // that exact probe form so native and helper execute the same admitted call.
        String probeForm = delegationProbeForms.get(device + "/" + row + "/" + dtype);
        INDArray[] sample = applyProbeFormInputs(sampleInputsFor(catalogRow, 0), probeForm);

        // Only ever add/remove `disableName` from whatever the suite's own baseline disabled set
        // already was (ND4J_HELPERS_DISABLED et al.): never blanket-clear it, which could silently
        // re-enable an unrelated engine some outer fixture deliberately disabled for the whole run.
        env.setDisabledHelperEngines(withDisabled(disabledBefore, disableName));
        DynamicCustomOp nativeOp = buildEagerOpWithProbeForm(catalogRow, dupAll(sample), probeForm);
        INDArray[][] nativeHolder = new INDArray[1][];
        List<HelperEngineTiming.Row> nativeTiming = HelperEngineTiming.capture(row + "/" + dtype + "/native",
                () -> nativeHolder[0] = Nd4j.exec(nativeOp));
        assertTrue(!HelperEngineTiming.opRow(nativeTiming, build.opName).ranOn(timingLabel),
                row + "/" + dtype + ": " + disableName + " helper ran even while disabled");
        INDArray[] nativeResult = dupAll(nativeHolder[0]);

        env.setDisabledHelperEngines(withoutDisabled(disabledBefore, disableName));
        DynamicCustomOp helperOp = buildEagerOpWithProbeForm(catalogRow, dupAll(sample), probeForm);
        INDArray[][] helperHolder = new INDArray[1][];
        List<HelperEngineTiming.Row> helperTiming = HelperEngineTiming.capture(row + "/" + dtype + "/helper",
                () -> helperHolder[0] = Nd4j.exec(helperOp));
        boolean helperRan = HelperEngineTiming.opRow(helperTiming, build.opName).ranOn(timingLabel);
        // This case exists only because the catalog census (COVERAGE_DELEGATION_EAGER_DTYPE)
        // admitted (device, row, dtype) -- i.e. the SAME isUsableWithVersionCheck gate a real call
        // makes already answered "usable" for it once. `helperRan` just asked that identical gate
        // again, right now, through a real Nd4j.exec(). A "no" here is never a legitimate skip: it is
        // the census and the live admission authority disagreeing about the same (device, row, dtype)
        // cell. Name both answers and fail -- fix the admission authority (share one source of truth
        // between census and live isUsable()/PLATFORM_CHECK), never silently drop the case.
        assertTrue(helperRan, row + "/" + dtype + ": the catalog census admitted this (device=" + device
                + ", row, dtype) cell, but the live " + disableName + " helper declined it just now; live decline: "
                + lastDeclineReason(device, row));
        INDArray[] helperResult = dupAll(helperHolder[0]);

        assertEquals(nativeResult.length, helperResult.length, row + "/" + dtype + ": output count mismatch");
        for (int i = 0; i < nativeResult.length; i++) {
            // Not a plain assertEquals(INDArray, INDArray): the shared sample deliberately contains
            // NaN/+-Inf (INDArray equality treats NaN != NaN), and MATMUL/CONVOLUTION rows legitimately
            // reassociate under a vendor GEMM/conv -- KernelCatalogComparison holds every row to the
            // SAME policy KernelSpecLaneRowParityTest uses (contraction bound for MATMUL/CONVOLUTION,
            // NaN/Inf-safe raw-bit comparison otherwise).
            String context = row + "/" + dtype + ": output " + i + " differs between native and " + disableName
                    + " delegation";
            INDArray compared = KernelCatalogComparison.withDeclaredVendorEdges(
                    device, row, context, sample,
                    VendorEdgeContract.CallParams.ofDeclarableOp(build.opName, dtype, helperOp.tArgs(), sample),
                    nativeResult[i], helperResult[i], null);
            KernelCatalogComparison.assertOutputMatches(catalogRow, context, sample, nativeResult[i],
                    compared, i);
        }
    }

    private static INDArray[] applyProbeFormInputs(INDArray[] inputs, String probeForm) {
        if (probeForm == null || probeForm.isEmpty() || inputs.length < 2) return inputs;
        INDArray[] adjusted = Arrays.copyOf(inputs, inputs.length);
        if ("one-element operand".equals(probeForm)) {
            INDArray src = inputs[1];
            double chosen = 2.0;
            INDArray flat = src.reshape(src.length());
            for (long i = 0; i < flat.length(); i++) {
                double v = flat.getDouble(i);
                if (Double.isFinite(v) && v != 0.0) {
                    chosen = v;
                    break;
                }
            }
            adjusted[1] = Nd4j.scalar(src.dataType(), chosen);
        } else if ("operand broadcast along axis 0".equals(probeForm) && inputs[1].rank() >= 2) {
            adjusted[1] = inputs[1].get(NDArrayIndex.interval(0, 1), NDArrayIndex.all()).dup();
        } else if ("operand broadcast along axis 1".equals(probeForm) && inputs[1].rank() >= 2) {
            adjusted[1] = inputs[1].get(NDArrayIndex.all(), NDArrayIndex.interval(0, 1)).dup();
        }
        return adjusted;
    }

    private static DynamicCustomOp buildEagerOpWithProbeForm(CatalogRow catalogRow, INDArray[] inputs,
                                                             String probeForm) {
        DynamicCustomOp op = buildEagerOp(catalogRow, inputs);
        if ("integer-factor upscale".equals(probeForm) && inputs.length >= 1 && inputs[0].rank() >= 3) {
            long[] iArgs = op.iArgs();
            if (iArgs != null && iArgs.length >= 2) {
                iArgs[0] = inputs[0].size(1) * 2;
                iArgs[1] = inputs[0].size(2) * 2;
                op.clearIArguments();
                op.addIArgument(iArgs);
            }
        }
        return op;
    }

    // ── KernelSpec contract parity: no delegation/translation backend owns a dtype table ─────────
    //
    // The delegationMatchesNative cases above prove a vendor's helper and the native op AGREE on the
    // dtypes the vendor admitted. They cannot see a dtype the vendor admitted that the row's
    // KernelSpec contract never declares, a dtype the contract declares that the vendor silently
    // dropped, or a compiled graph lane (OpenVINO, oneDNN Graph, ACL, NNAPI, MLX, CPU-MLIR,
    // StableHLO/TPU, Hexagon, ...) whose census disagrees with the contract. The tests below compare
    // every backend's admitted dtype set with the one query surface (KernelSpecContract, backed by
    // NativeOps#kernelSpecContractReport / kernelSpecCoverageCensusReport), for EVERY row.

    private static final Pattern DELEGATION_ROW_LINE = Pattern.compile(
            "^COVERAGE_DELEGATION_EAGER (\\S+) (\\S+) (\\S+) (?:DERIVED|HAND_WRITTEN)$", Pattern.MULTILINE);

    /** The inventory's registered-lane line (appendKernelLaneTableLines): the same registry the census's COVERAGE_LANES iterates. */
    private static final Pattern COVERAGE_TABLE_LANES_LINE =
            Pattern.compile("^COVERAGE_TABLE_LANES (\\S*)$", Pattern.MULTILINE);

    /** Verdicts {@code KernelSpecContract#coverage} cells may carry (KernelLaneCoverage.h). Only
     *  CENTRAL_TYPED_ADMISSION is an admission: SUPPLY is the lane running the slot's own native op as a
     *  native region, a verdict the census reports and {@code KernelSpecContract#admits} never answers
     *  true for. */
    private static final Set<String> COVERAGE_VERDICTS = new LinkedHashSet<>(Arrays.asList(
            "CENTRAL_TYPED_ADMISSION", "SUPPLY", "DECLINE", "NATIVE_DEFERRED", "DEVICE_BUILD_UNVERIFIED"));

    /** The cause tokens KernelLaneCoverage.cpp stamps when NO cause was recorded
     *  (makeKernelLaneCoverageCell's "UNSPECIFIED" default, classifyLaneCoverageCause's empty-reason
     *  and missing-row buckets). A non-admission cell carrying one is an unexplained subset. */
    private static final Set<String> UNRECORDED_CAUSES = new LinkedHashSet<>(Arrays.asList(
            "UNSPECIFIED", "PROBE_EMPTY_REASON", "NO_ROW"));

    /** Every dtype the row's contract declares anywhere: any input position of any signature, or
     *  any signature's output set. A row that states no signature (a body-less CANONICAL row or a
     *  variadic fold) declares its effective dtype mask {@link KernelSpecContract#getDtypes()}, the
     *  documented fallback {@link KernelSpecContract#acceptedInputTypes} answers from. */
    private static Set<DataType> contractDtypes(KernelSpecContract contract) {
        Set<DataType> declared = EnumSet.noneOf(DataType.class);
        for (OpSignature signature : contract.getSignatures()) {
            for (Set<DataType> position : signature.getInputs()) declared.addAll(position);
            declared.addAll(signature.getOutput());
        }
        if (contract.getSignatures().isEmpty()) declared.addAll(contract.getDtypes());
        return declared;
    }

    /** {@code device -> rows} of the report's {@code COVERAGE_DELEGATION_EAGER} census. */
    private static Map<String, Set<String>> delegationRowsByDevice(String report) {
        Map<String, Set<String>> rowsByDevice = new TreeMap<>();
        Matcher rows = DELEGATION_ROW_LINE.matcher(report);
        while (rows.find()) {
            rowsByDevice.computeIfAbsent(rows.group(1), device -> new TreeSet<>()).add(rows.group(3));
        }
        return rowsByDevice;
    }

    /** {@code device -> row -> admitted dtypes} of the report's {@code COVERAGE_DELEGATION_EAGER_DTYPE}
     *  lines; a code {@code dtypeFromCode} cannot name is recorded in {@code violations}. */
    private static Map<String, Map<String, Set<DataType>>> delegationAdmittedDtypes(String report,
                                                                                    List<String> violations) {
        Map<String, Map<String, Set<DataType>>> admitted = new TreeMap<>();
        Matcher lines = DELEGATION_DTYPE_ROW.matcher(report);
        while (lines.find()) {
            DataType dtype = dtypeFromCode(lines.group(4));
            if (dtype == null) {
                violations.add(lines.group(1) + "/" + lines.group(3) + ": census dtype code '" + lines.group(4)
                        + "' names no DataType");
                continue;
            }
            admitted.computeIfAbsent(lines.group(1), device -> new TreeMap<>())
                    .computeIfAbsent(lines.group(3), row -> EnumSet.noneOf(DataType.class)).add(dtype);
        }
        return admitted;
    }

    /** {@code canonical row -> dtypes the census sweeps for it}, from the structured coverage cells
     *  (every registered lane sweeps the same {@code effectiveKernelSpecDtypes} universe, which
     *  {@link #compiledLaneCensusIsTheKernelSpecUniverseForEveryEngine} proves per engine). */
    private static Map<String, Set<DataType>> censusUniverseByRow() {
        Map<String, Set<DataType>> universe = new HashMap<>();
        for (KernelSpecContract.CoverageCell cell : KernelSpecContract.allCoverageCells()) {
            universe.computeIfAbsent(cell.getRow(), row -> EnumSet.noneOf(DataType.class)).add(cell.getDtype());
        }
        return universe;
    }

    /** Where a failing check writes its whole violation list: the batch log directory (the parent of the
     *  {@code dl4j.test.results.dir} store run_test_batch.sh hands every test JVM), outside a batch {@code target/}. */
    private static Path violationsFile(String what) {
        String results = System.getProperty("dl4j.test.results.dir", "").trim();
        Path dir = Paths.get("target");
        if (!results.isEmpty() && !results.startsWith("${")) {
            Path batchLogDir = Paths.get(results).toAbsolutePath().getParent();
            if (batchLogDir != null) dir = batchLogDir;
        }
        return dir.resolve("delegation-catalog-violations-" + what.replaceAll("[^A-Za-z0-9]+", "-") + ".txt");
    }

    /** Fails with the first 80 violations in the message and every violation, one per line, in
     *  {@link #violationsFile}, so a count above the message's cap stays attributable line by line. */
    private static void failOnViolations(String what, List<String> violations) {
        if (violations.isEmpty()) return;
        int shown = Math.min(violations.size(), 80);
        Path file = violationsFile(what).toAbsolutePath();
        String written;
        try {
            Files.createDirectories(file.getParent());
            Files.write(file, violations, StandardCharsets.UTF_8);
            written = "all " + violations.size() + " written to " + file;
        } catch (IOException e) {
            written = "writing the full list to " + file + " failed: " + e.getMessage();
        }
        fail(what + ": " + violations.size() + " violation(s)"
                + (shown < violations.size() ? " (first " + shown + " shown)" : "") + " [" + written + "]\n  "
                + String.join("\n  ", violations.subList(0, shown)));
    }

    /** Eager vendors: every row a vendor names, and every dtype it admits for that row, is one the
     *  KernelSpec contract declares -- a vendor-local dtype table can never widen the contract. And
     *  every compiled-in vendor must appear in the census at all. */
    @Test
    void delegationCensusStaysInsideTheKernelSpecContract() {
        String report = Nd4j.getNativeOps().kernelSpecDelegationCensusReport();
        List<String> violations = new ArrayList<>();

        Map<String, Set<String>> rowsByDevice = delegationRowsByDevice(report);
        Set<String> knownDevices = new LinkedHashSet<>();
        for (VendorEngine vendor : VENDOR_ENGINES) knownDevices.add(vendor.device);
        Set<String> compiledIn = compiledInHelperEngineNames();
        String buildInfo = Nd4j.getBackend().buildInfo();
        for (VendorEngine vendor : VENDOR_ENGINES) {
            if ("cudnn_delegation_eager".equals(vendor.device) && (buildInfo == null || !buildInfo.contains("HAVE_CUDNN"))) {
                continue;
            }
            if (compiledIn.contains(vendor.disableName) && !rowsByDevice.containsKey(vendor.device)) {
                violations.add(vendor.device + ": compiled in (" + vendor.disableName
                        + ") but the delegation census names no row for it");
            }
        }
        for (Map.Entry<String, Set<String>> device : rowsByDevice.entrySet()) {
            if (!knownDevices.contains(device.getKey())) {
                violations.add(device.getKey() + ": a delegation vendor this suite's VENDOR_ENGINES does not list");
            }
            for (String row : device.getValue()) {
                if (KernelSpecContract.contract(row) == null) {
                    violations.add(device.getKey() + "/" + row + ": delegation census names a row with no "
                            + "KernelSpec contract");
                }
            }
        }

        Map<String, Map<String, Set<DataType>>> admitted = delegationAdmittedDtypes(report, violations);
        for (Map.Entry<String, Map<String, Set<DataType>>> device : admitted.entrySet()) {
            for (Map.Entry<String, Set<DataType>> row : device.getValue().entrySet()) {
                KernelSpecContract contract = KernelSpecContract.contract(row.getKey());
                if (contract == null) {
                    violations.add(device.getKey() + "/" + row.getKey() + ": admits dtypes " + row.getValue()
                            + " for a row with no KernelSpec contract");
                    continue;
                }
                Set<DataType> declared = contractDtypes(contract);
                Set<DataType> outside = EnumSet.noneOf(DataType.class);
                outside.addAll(row.getValue());
                outside.removeAll(declared);
                if (!outside.isEmpty()) {
                    violations.add(device.getKey() + "/" + row.getKey() + ": admits " + outside
                            + " which no signature of the contract declares (declared " + declared + ")");
                }
            }
        }
        failOnViolations("eager delegation census vs KernelSpecContract", violations);
    }

    /** Eager vendors (ADR-0168, "Acceptance and coverage"): a vendor covers a row when its mapping
     *  translates the call, so every (vendor, row) the census lists takes at least one call, and
     *  takes none outside the dtypes the row's contract declares. A call the mapping does not take
     *  runs the native op: no cause is recorded or required for it. A mapping whose vendor kernel is
     *  not correctly rounded translates its calls like any other: the vendor runs them, and the accuracy
     *  of its result is decided by that row's comparison, never by whether the row is covered. */
    @Test
    void delegationTranslatesEveryListedRowWithinTheContractDtypes() {
        String report = Nd4j.getNativeOps().kernelSpecDelegationCensusReport();
        List<String> violations = new ArrayList<>();
        Map<String, Set<DataType>> universe = censusUniverseByRow();
        Map<String, Map<String, Set<DataType>>> admitted = delegationAdmittedDtypes(report, violations);
        Map<String, Set<String>> listed = delegationRowsByDevice(report);
        for (Map.Entry<String, Set<String>> device : listed.entrySet()) {
            for (String row : device.getValue()) {
                KernelSpecContract contract = KernelSpecContract.contract(row);
                String canonical = contract != null ? contract.getName() : row;
                Set<DataType> expected = universe.get(canonical);
                if (expected == null || expected.isEmpty()) {
                    violations.add(device.getKey() + "/" + row + ": the coverage census sweeps no dtype for this row");
                    continue;
                }
                Set<DataType> got = EnumSet.noneOf(DataType.class);
                got.addAll(admitted.getOrDefault(device.getKey(), Collections.emptyMap())
                        .getOrDefault(row, EnumSet.noneOf(DataType.class)));
                Set<DataType> outside = EnumSet.noneOf(DataType.class);
                outside.addAll(got);
                outside.removeAll(expected);
                if (!outside.isEmpty()) {
                    violations.add(device.getKey() + "/" + row + ": admits " + outside
                            + " outside the contract's census universe " + expected);
                }
                if (got.isEmpty()) {
                    violations.add(device.getKey() + "/" + row + ": listed as a delegated row, but the mapping "
                            + "translates no call of it (contract dtypes " + expected + ")");
                }
            }
        }
        failOnViolations("eager delegation rows vs KernelSpecContract dtypes", violations);
    }

    /** Compiled graph lanes (every engine the census registers): each lane sweeps the SAME
     *  (row, dtype) universe, each cell's dtype is declared by the row's contract, the verdict is a
     *  known one, and every non-admission cell (a SUPPLY cell included) records a real cause (and, for
     *  DECLINE / NATIVE_DEFERRED / DEVICE_BUILD_UNVERIFIED, the explanation). The contract's
     *  {@code admits} answers true for a cell exactly when its verdict is CENTRAL_TYPED_ADMISSION. */
    @Test
    void compiledLaneCensusIsTheKernelSpecUniverseForEveryEngine() {
        String report = Nd4j.getNativeOps().kernelSpecCatalogInventoryReport();
        List<String> violations = new ArrayList<>();

        Matcher lanesLine = COVERAGE_TABLE_LANES_LINE.matcher(report);
        assertTrue(lanesLine.find(), "the catalog inventory carries no COVERAGE_TABLE_LANES line");
        Set<String> lanes = splitCommaList(lanesLine.group(1));
        assertTrue(!lanes.isEmpty(), "COVERAGE_TABLE_LANES names no registered lane");

        Map<String, Set<String>> keysByEngine = new TreeMap<>();
        Set<String> universeKeys = new TreeSet<>();
        for (KernelSpecContract.CoverageCell cell : KernelSpecContract.allCoverageCells()) {
            // The cell's census key: its dtype, or a (dtype, target) pair for a row whose output type is a call
            // argument (cast, bitcast, ggml_dequantize), so no pair cell merges into another.
            String key = cell.getRow() + " " + cell.getKey();
            keysByEngine.computeIfAbsent(cell.getEngine(), engine -> new TreeSet<>()).add(key);
            universeKeys.add(key);

            String where = cell.getEngine() + "/" + cell.getRow() + "/" + cell.getKey();
            if (!COVERAGE_VERDICTS.contains(cell.getVerdict())) {
                violations.add(where + ": unknown verdict '" + cell.getVerdict() + "'");
            }
            boolean admitted = "CENTRAL_TYPED_ADMISSION".equals(cell.getVerdict());
            boolean admits = cell.getTargetDtype() == null
                    ? KernelSpecContract.admits(cell.getRow(), cell.getEngine(), cell.getDtype())
                    : KernelSpecContract.admits(cell.getRow(), cell.getEngine(), cell.getDtype(), cell.getTargetDtype());
            if (admits != admitted) {
                violations.add(where + ": KernelSpecContract.admits disagrees with the verdict "
                        + cell.getVerdict() + " (only CENTRAL_TYPED_ADMISSION admits; SUPPLY is reported, not admitted)");
            }
            if (admitted) continue;
            if (cell.getCause().isEmpty() || UNRECORDED_CAUSES.contains(cell.getCause())) {
                violations.add(where + ": " + cell.getVerdict() + " with no recorded cause ('" + cell.getCause() + "')");
            }
            boolean needsDetail = "DECLINE".equals(cell.getVerdict()) || "NATIVE_DEFERRED".equals(cell.getVerdict())
                    || "DEVICE_BUILD_UNVERIFIED".equals(cell.getVerdict());
            if (needsDetail && cell.getDetail().isEmpty()) {
                violations.add(where + ": " + cell.getVerdict() + " with an empty explanation");
            }
        }

        for (String lane : lanes) {
            if (!keysByEngine.containsKey(lane)) {
                violations.add(lane + ": registered in COVERAGE_TABLE_LANES but the census carries no cell for it");
            }
        }
        for (Map.Entry<String, Set<String>> engine : keysByEngine.entrySet()) {
            if (!lanes.contains(engine.getKey())) {
                violations.add(engine.getKey() + ": census cells for an engine COVERAGE_TABLE_LANES does not register");
            }
            Set<String> missing = new TreeSet<>(universeKeys);
            missing.removeAll(engine.getValue());
            if (!missing.isEmpty()) {
                List<String> sample = new ArrayList<>(missing).subList(0, Math.min(missing.size(), 8));
                violations.add(engine.getKey() + ": omits " + missing.size() + " (row dtype) cell(s) another lane "
                        + "sweeps, e.g. " + sample);
            }
        }

        for (KernelSpecContract.CoverageCell cell : KernelSpecContract.allCoverageCells()) {
            KernelSpecContract contract = KernelSpecContract.contract(cell.getRow());
            String where = cell.getEngine() + "/" + cell.getRow() + "/" + cell.getKey();
            if (contract == null) {
                violations.add(where + ": census cell for a row with no KernelSpec contract");
            } else {
                boolean admitted = "CENTRAL_TYPED_ADMISSION".equals(cell.getVerdict());
                Set<DataType> signatureDtypes = contractDtypes(contract);
                Set<DataType> effectiveDtypes = contract.getDtypes();
                if (admitted && !contract.getSignatures().isEmpty() && !signatureDtypes.contains(cell.getDtype())) {
                    violations.add(where + ": census admits a dtype no signature of the contract declares (declared "
                            + signatureDtypes + ")");
                } else if (!admitted && !signatureDtypes.contains(cell.getDtype())
                        && !effectiveDtypes.contains(cell.getDtype())) {
                    violations.add(where + ": census sweeps a dtype neither the contract signatures nor effective "
                            + "native mask declares (declared " + signatureDtypes + ", effective " + effectiveDtypes
                            + ")");
                }
            }
        }
        failOnViolations("compiled lane census vs KernelSpecContract", violations);
    }

    /** The query surface must be able to ANSWER for every op a backend translates: each row an eager
     *  vendor names, or a compiled lane admits centrally, has a contract that answers a dtype query:
     *  a typed signature, a variadic spec, or (for a body-less row) its effective dtype mask, which
     *  {@link KernelSpecContract#acceptedInputTypes} documents as the fallback. A row whose contract
     *  answers none of these cannot be queried, so its backend would have to keep a local table. */
    @Test
    void everyTranslatedRowExposesATypedContract() {
        String report = Nd4j.getNativeOps().kernelSpecDelegationCensusReport();
        Set<String> translated = new TreeSet<>();
        for (Set<String> rows : delegationRowsByDevice(report).values()) translated.addAll(rows);
        for (KernelSpecContract.CoverageCell cell : KernelSpecContract.allCoverageCells()) {
            if ("CENTRAL_TYPED_ADMISSION".equals(cell.getVerdict())) translated.add(cell.getRow());
        }
        List<String> violations = new ArrayList<>();
        for (String row : translated) {
            KernelSpecContract contract = KernelSpecContract.contract(row);
            if (contract == null) {
                violations.add(row + ": translated by a backend but has no KernelSpec contract");
            } else if (contract.getSignatures().isEmpty() && contract.getVariadic() == null
                    && contract.getDtypes().isEmpty()) {
                violations.add(row + ": translated by a backend but its contract answers no dtype query: no typed "
                        + "signature, no variadic spec and an empty effective dtype mask (numInputs=" + contract.getNumInputs() + ", category=" + contract.getCategory() + ")");
            }
        }
        failOnViolations("translated rows without a queryable typed contract", violations);
    }

    private static String withDisabled(String baseline, String name) {
        LinkedHashSet<String> names = splitCommaList(baseline);
        names.add(name);
        return String.join(",", names);
    }

    private static String withoutDisabled(String baseline, String name) {
        LinkedHashSet<String> names = splitCommaList(baseline);
        names.remove(name);
        return String.join(",", names);
    }

    private static LinkedHashSet<String> splitCommaList(String csv) {
        LinkedHashSet<String> names = new LinkedHashSet<>();
        if (csv == null || csv.isEmpty()) return names;
        for (String token : csv.split(",")) {
            String trimmed = token.trim();
            if (!trimmed.isEmpty()) names.add(trimmed);
        }
        return names;
    }

    private static INDArray[] dupAll(INDArray[] arrays) {
        INDArray[] out = new INDArray[arrays.length];
        for (int i = 0; i < arrays.length; i++) out[i] = arrays[i].dup();
        return out;
    }
}
