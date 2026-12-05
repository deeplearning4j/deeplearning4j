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

import java.util.ArrayList;
import java.util.Arrays;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.TreeSet;
import java.util.function.Supplier;
import java.util.regex.Matcher;
import java.util.regex.Pattern;
import java.util.stream.Stream;
import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.EnumSource;
import org.junit.jupiter.params.provider.MethodSource;
import org.eclipse.deeplearning4j.nd4j.autodiff.samediff.KernelCatalogComparison.ElementParity;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.execution.BackendPlanManager;
import org.nd4j.autodiff.samediff.execution.DspHandle;
import org.nd4j.autodiff.samediff.execution.GraphExecutionMode;
import org.nd4j.autodiff.samediff.internal.InferenceSession;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.contract.KernelSpecContract;
import org.nd4j.linalg.api.ops.custom.BitCast;
import org.nd4j.linalg.factory.DeviceProfileOverride;
import org.nd4j.linalg.factory.Nd4j;

import static org.eclipse.deeplearning4j.nd4j.autodiff.samediff.KernelCatalogComparison.specialValueParity;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * The shared device-type legalization (ADR-0184): a lane whose device lacks a type computes it
 * exactly in its lowering, and never declines it at admission or substitutes a narrower one.
 * One policy ({@code DeviceProfile::legalizes} over each engine's
 * {@code registerEngineTypeLegalizations} declaration) is read by every lane:
 * <ul>
 *   <li>{@code FP64_SOFT_EXACT} -- DOUBLE on a device with no f64: its 64-bit IEEE pattern, every
 *       operation the integer sequence of the one central soft binary64
 *       ({@code kernelspec/SoftFloat64.h});</li>
 *   <li>{@code INT64_WORD_PAIR} -- a 64-bit integer on a device without int64, as two 32-bit
 *       words;</li>
 *   <li>{@code STORAGE8_PACKED} / {@code STORAGE16_PACKED} -- 8- and 16-bit storage widened to
 *       int32 compute;</li>
 *   <li>{@code FP8_WIDEN_NARROW} -- FP8 / HALF / BFLOAT16 storage computed in FLOAT32 and rounded
 *       back with native rounding by the central conversion compositions.</li>
 * </ul>
 *
 * <p><b>What runs where.</b> A host executes only its own device class's lowering, so the proof is
 * in three layers, each of which fails loudly rather than skipping a gap:
 * <ol>
 *   <li><em>Census</em> (no execution, every artifact): the coverage census runs each lane's real
 *       emission probe under every canonical device profile ({@code mlx:apple-m},
 *       {@code mlx:cpu}, the Level Zero tiers, {@code tpu:v4}/{@code tpu:v5e}), so the Metal,
 *       Intel-GPU and TPU admissions are exercised on a Linux CPU host. The tests below read the
 *       report: the policy rows, no cell declined for a capability its engine legalizes, DOUBLE
 *       admitted on every device that has no f64, the Metal float MAX/MIN/ARGMAX/ARGMIN folds
 *       admitted on the order key, and the MOMENTS rows admitted by MLX and StableHLO.</li>
 *   <li><em>Arithmetic</em> (native self-check, every host): the catalog report carries the
 *       verdict of {@code deviceTypeLegalizationSelfCheck}, which holds the word-pair arithmetic,
 *       the packed storage, the soft binary64 (every operation, bit for bit, over specials,
 *       subnormals, ties and a pseudo-random corpus) and the monotone order key to native
 *       arithmetic, with no device.</li>
 *   <li><em>Execution</em> on the MLX CPU class (when MLX is built into the artifact): MOMENTS,
 *       DOUBLE, INT64, FP8 / HALF / BFLOAT16 storage and float extrema rows, each pinned to the MLX
 *       lane and compared bit for bit with helpers-off native eager. Where a row's lowering
 *       differs by device (the soft DOUBLE and the order-key extrema run on Metal only) the
 *       Apple-only row skips with that reason on other hosts.</li>
 * </ol>
 *
 * <p>Every comparison is on raw storage bits ({@link BitCast} into an equal-width integer type),
 * never a floating {@code ==}: a signed zero that differs is a failure. A NaN is judged by
 * ADR-0154's Rule 1 (2026-11-28) through the parity oracle
 * ({@link KernelCatalogComparison#specialValueParity}). Wherever native computes a NaN the lane must
 * compute a NaN, of any payload and sign. A NaN never matches a value, and an infinity matches only
 * itself. Every row here is VALUE_COMPUTE: arithmetic, neg, max / min, moments, float conversions.
 */
@Tag("dsp")
class DeviceTypeLegalizationTest {

    private static final String MLX = "MLX Apple Silicon";
    private static final String MLX_ENGINE = "mlx";
    private static final String STABLEHLO_ENGINE = "stablehlo";
    private static final String LEVEL_ZERO_ENGINE = "levelzero";
    private static final String VULKAN_ENGINE = "vulkan";
    /** A removal of the Vulkan device's f64 and int64: legal on any artifact (DeviceProfileOverrideTest's REDUCED_MORE). */
    private static final String VULKAN_WITHOUT_FP64_INT64 = "vulkan=-FP64,-INT64";
    private static final String METAL_PROFILE = "mlx:apple-m";
    private static final String MLX_CPU_PROFILE = "mlx:cpu";
    private static final String MLX_CUDA_PROFILE = "mlx:cuda";
    private static final String MLX_ABSENT = MLX + " is not built into this binary/host; nothing to execute here";

    private static final List<String> LEGALIZATIONS = Arrays.asList(
            "INT64_WORD_PAIR", "FP64_SOFT_EXACT", "STORAGE8_PACKED", "STORAGE16_PACKED", "FP8_WIDEN_NARROW");
    private static final List<String> LEGALIZABLE_TYPES = Arrays.asList(
            "DOUBLE", "INT64", "UINT64", "BOOL", "INT8", "UINT8", "FLOAT8", "FLOAT8_E5M2", "INT16", "UINT16",
            "BFLOAT16");
    private static final List<String> SELF_CHECK_GROUPS = Arrays.asList(
            "policy", "wordPair", "packedStorage", "softFloat64", "softFloat32", "monotoneKey");

    /** The legalization that stands in for each capability a census cell can decline for (DEVICE_LIMIT:CAP). */
    private static final Map<String, String> LEGALIZATION_OF_CAPABILITY = capabilityLegalizations();

    /** The decline text of a float MAX / MIN / ARGMAX / ARGMIN fold that compares in the library on a flushing device. */
    private static final String FLUSHING_LIBRARY_FOLD =
            "in its library fold, and the device's float comparisons are not IEEE-exact";
    /** The decline text of a lane that declares no coverage for the coupled (n, mean, M2) fold. */
    private static final String COUPLED_MOMENTS_DECLINE = "REDUCE MOMENTS folds a coupled multi-value state";

    /** "COVERAGE_PROFILE engine device row dtype VERDICT [cause [reason]]" (engineLaneCoverage). */
    private static final Pattern COVERAGE_PROFILE_ROW = Pattern.compile(
            "^COVERAGE_PROFILE (\\S+) (\\S+) (\\S+) (\\S+) "
                    + "(CENTRAL_TYPED_ADMISSION|SUPPLY|DECLINE|NATIVE_DEFERRED|DEVICE_BUILD_UNVERIFIED)"
                    + "(?: (\\S+)(?: (.*))?)?$",
            Pattern.MULTILINE);
    /** "DEVICE_TYPE_LEGALIZATION engine=e device=id legalizes=[names] admits=[types]". */
    private static final Pattern DEVICE_TYPE_LEGALIZATION_ROW = Pattern.compile(
            "^DEVICE_TYPE_LEGALIZATION engine=(\\S+) device=(\\S+) legalizes=\\[([^\\]]*)\\] admits=\\[([^\\]]*)\\]$",
            Pattern.MULTILINE);
    /** "DEVICE_TYPE_LEGALIZATION_SELF_CHECK groups=names defects=n". */
    private static final Pattern SELF_CHECK_ROW = Pattern.compile(
            "^DEVICE_TYPE_LEGALIZATION_SELF_CHECK groups=(\\S+) defects=(\\d+)$", Pattern.MULTILINE);
    /** "DEVICE_TYPE_LEGALIZATION_SELF_CHECK_TIMING group=nus... total=nus": each arithmetic group's one run, at catalog init. */
    private static final Pattern SELF_CHECK_TIMING_ROW = Pattern.compile(
            "^DEVICE_TYPE_LEGALIZATION_SELF_CHECK_TIMING((?: \\w+=\\d+us)+) total=(\\d+)us$", Pattern.MULTILINE);
    /** "COVERAGE_LANE_PROFILES engine device..." : the canonical profiles one lane is evaluated under. */
    private static final Pattern LANE_PROFILES_ROW = Pattern.compile(
            "^COVERAGE_LANE_PROFILES (\\S+)(?: (.*))?$", Pattern.MULTILINE);
    private static final Pattern DEVICE_LIMIT_CAUSE = Pattern.compile("^DEVICE_LIMIT:([A-Z0-9_]+)");

    private static Map<String, String> capabilityLegalizations() {
        Map<String, String> map = new LinkedHashMap<>();
        map.put("FP64", "FP64_SOFT_EXACT");
        map.put("INT64", "INT64_WORD_PAIR");
        map.put("STORAGE8", "STORAGE8_PACKED");
        map.put("STORAGE16", "STORAGE16_PACKED");
        map.put("FP8", "FP8_WIDEN_NARROW");
        return map;
    }

    private boolean previousHelpers;
    private boolean previousDsp;

    @BeforeEach
    void setUp() {
        previousHelpers = Nd4j.getEnvironment().helpersAllowed();
        previousDsp = InferenceSession.isDynamicShapePlanEnabled();
        Nd4j.getEnvironment().allowHelpers(false);
    }

    @AfterEach
    void tearDown() {
        Nd4j.getEnvironment().allowHelpers(previousHelpers);
        InferenceSession.setDynamicShapePlanEnabled(previousDsp);
    }

    // ── report parsing ───────────────────────────────────────────────────────────────────────────────

    private static String cachedReport;

    /**
     * The coverage section (COVERAGE_PROFILE cells, the COVERAGE_LANE_PROFILES lines) and the device-type
     * legalization section (the policy rows, the parity corpus): every line the census tests here parse, without
     * the catalog check's other sections.
     */
    private static synchronized String catalogReport() {
        if (cachedReport == null) {
            cachedReport = Nd4j.getNativeOps().kernelSpecCatalogSectionReport("coverage") + "\n"
                    + Nd4j.getNativeOps().kernelSpecDeviceTypeLegalizationReport();
        }
        return cachedReport;
    }

    private static String cachedLegalizationReport;

    /**
     * The device-type legalization section alone (the policy rows, the self-check verdict and timing, the
     * override and parity-corpus lines): the full report's own text for that section, without its coverage and
     * reference sweeps. Tests that read COVERAGE cells keep {@link #catalogReport()}.
     */
    private static synchronized String legalizationReport() {
        if (cachedLegalizationReport == null) {
            cachedLegalizationReport = Nd4j.getNativeOps().kernelSpecDeviceTypeLegalizationReport();
        }
        return cachedLegalizationReport;
    }

    /** One COVERAGE_PROFILE cell: a lane's verdict for one (row, dtype) under one canonical device profile. */
    private static final class Cell {
        final String engine;
        final String device;
        final String row;
        final String dtype;
        final String verdict;
        final String cause;
        final String reason;

        Cell(String engine, String device, String row, String dtype, String verdict, String cause, String reason) {
            this.engine = engine;
            this.device = device;
            this.row = row;
            this.dtype = dtype;
            this.verdict = verdict;
            this.cause = cause;
            this.reason = reason;
        }

        boolean admitted() {
            return "CENTRAL_TYPED_ADMISSION".equals(verdict);
        }

        String describe() {
            return engine + " " + device + " " + row + " " + dtype + " " + verdict + " " + cause + " " + reason;
        }
    }

    /** One DEVICE_TYPE_LEGALIZATION row: what a device's engine legalizes for it and the types that makes admitted. */
    private static final class Legalization {
        final List<String> legalizes;
        final List<String> admits;

        Legalization(List<String> legalizes, List<String> admits) {
            this.legalizes = legalizes;
            this.admits = admits;
        }
    }

    private static List<String> csv(String text) {
        List<String> items = new ArrayList<>();
        for (String item : text.split(",")) {
            if (!item.trim().isEmpty()) items.add(item.trim());
        }
        return items;
    }

    /** The cells of one engine, or of every engine when {@code engine} is null. */
    private static List<Cell> cellsOf(String report, String engine) {
        List<Cell> cells = new ArrayList<>();
        Matcher m = COVERAGE_PROFILE_ROW.matcher(report);
        while (m.find()) {
            if (engine != null && !engine.equals(m.group(1))) continue;
            cells.add(new Cell(m.group(1), m.group(2), m.group(3), m.group(4), m.group(5),
                    m.group(6) == null ? "" : m.group(6), m.group(7) == null ? "" : m.group(7)));
        }
        return cells;
    }

    /** One engine's device id -> that device's legalization row; a device whose engine legalizes nothing has none. */
    private static Map<String, Legalization> legalizationsOf(String report, String engine) {
        Map<String, Legalization> byDevice = new LinkedHashMap<>();
        Matcher m = DEVICE_TYPE_LEGALIZATION_ROW.matcher(report);
        while (m.find()) {
            if (engine.equals(m.group(1))) byDevice.put(m.group(2), new Legalization(csv(m.group(3)), csv(m.group(4))));
        }
        return byDevice;
    }

    /** The canonical profiles one lane is evaluated under; null when the lane is not registered in this artifact. */
    private static List<String> profileDevicesOf(String report, String engine) {
        Matcher m = LANE_PROFILES_ROW.matcher(report);
        while (m.find()) {
            if (!engine.equals(m.group(1))) continue;
            return m.group(2) == null ? new ArrayList<String>() : Arrays.asList(m.group(2).trim().split(" "));
        }
        return null;
    }

    private static String reportLines(String report, String prefix) {
        StringBuilder lines = new StringBuilder();
        for (String line : report.split("\n")) {
            if (line.startsWith(prefix)) lines.append(line).append('\n');
        }
        return lines.toString();
    }

    private static Cell cellOf(List<Cell> cells, String device, String row, String dtype) {
        for (Cell cell : cells) {
            if (cell.device.equals(device) && cell.row.equals(row) && cell.dtype.equals(dtype)) return cell;
        }
        return null;
    }

    // ── census: the policy rows ──────────────────────────────────────────────────────────────────────

    /**
     * The policy report names only the five central legalizations and the types they carry, and no
     * narrowing: the lowering that had substituted a narrower float for DOUBLE
     * ({@code FP64_WIDEST_FLOAT}) is gone from the vocabulary, and no engine claims a conversion
     * the vocabulary does not define.
     */
    @Test
    void theLegalizationReportNamesOnlyTheCentralLegalizationsAndNeverANarrowing() {
        String report = legalizationReport();
        assertFalse(report.contains("FP64_WIDEST_FLOAT"),
                "a DOUBLE is computed exactly or held as its pattern, never narrowed to a wider-than-native float:\n"
                        + reportLines(report, "DEVICE_TYPE_LEGALIZATION"));
        Matcher rows = DEVICE_TYPE_LEGALIZATION_ROW.matcher(report);
        int printed = 0;
        List<String> unknown = new ArrayList<>();
        while (rows.find()) {
            printed++;
            for (String name : csv(rows.group(3))) {
                if (!LEGALIZATIONS.contains(name)) unknown.add(rows.group(1) + " " + rows.group(2) + " legalizes " + name);
            }
            for (String type : csv(rows.group(4))) {
                if (!LEGALIZABLE_TYPES.contains(type)) unknown.add(rows.group(1) + " " + rows.group(2) + " admits " + type);
            }
        }
        assertTrue(unknown.isEmpty(), "names outside the central vocabulary " + LEGALIZATIONS + " / "
                + LEGALIZABLE_TYPES + ": " + unknown);
        assumeTrue(printed > 0, "no engine of this artifact legalizes a device type, so the report prints no policy row: "
                + reportLines(report, "DEVICE_TYPE_LEGALIZATION"));
    }

    /**
     * The catalog report carries the verdict of the native self-check that holds the legalization's
     * reference arithmetic to native with no device: the policy over every registered engine's
     * profiles, the 64-bit word pairs, the packed 8- and 16-bit storage, the soft binary64 (add,
     * subtract, multiply, divide, sqrt, fused multiply-add, every comparison predicate, maximum /
     * minimum, the roundings, the conversions) and the monotone order key the Metal float extrema
     * fold decides on, over every pattern of the 16-bit formats and a corpus of the wider ones.
     */
    @Test
    void theHostSelfCheckOfTheLegalizationArithmeticRanAndHeld() {
        String report = legalizationReport();
        Matcher receipt = SELF_CHECK_ROW.matcher(report);
        assertTrue(receipt.find(), "the catalog report carries no DEVICE_TYPE_LEGALIZATION_SELF_CHECK receipt:\n"
                + reportLines(report, "DEVICE_TYPE_LEGALIZATION"));
        List<String> groups = csv(receipt.group(1));
        for (String group : SELF_CHECK_GROUPS) {
            assertTrue(groups.contains(group), "the self-check receipt lists " + groups + ", missing " + group);
        }
        assertEquals(0, Integer.parseInt(receipt.group(2)), () -> "the legalization self-check reports defects:\n"
                + legalizationDefects());
        // The arithmetic groups run once per process at catalog init: their measured cost is part of the receipt.
        Matcher timing = SELF_CHECK_TIMING_ROW.matcher(report);
        assertTrue(timing.find(), "the catalog report carries no DEVICE_TYPE_LEGALIZATION_SELF_CHECK_TIMING row:\n"
                + reportLines(report, "DEVICE_TYPE_LEGALIZATION"));
        Map<String, Long> microseconds = groupMicroseconds(timing.group(1));
        for (String group : SELF_CHECK_GROUPS) {
            if (!"policy".equals(group)) {
                assertTrue(microseconds.containsKey(group), "the self-check timing lists " + microseconds.keySet()
                        + ", missing " + group);
            }
        }
        System.out.println(timing.group(0));
    }

    /**
     * The section-scoped entry ({@code kernelSpecDeviceTypeLegalizationReport}, which the two tests above and
     * DeviceProfileOverrideTest read) renders exactly the text the full catalog report ends with -- the legalization
     * section is the last one the full report appends -- byte for byte, in this JVM, with and without a device-profile
     * override in force. Under the override the scoped report is taken first, so it cannot borrow state the full
     * report's coverage and reference sweeps set up. If the two differed, the scoped readers would be validating
     * different text.
     *
     * <p>Without an override the scoped entry, taken first, is held to the catalog's own device_type_legalization
     * section (kernelSpecCatalogSectionReport), byte for byte: ScopedCoverageReportWitnessTest's
     * catalogSectionsAreTheWholeReportsSlices holds every section, that one included, to the whole report's slice, so
     * the whole report is not rendered again here (SharedCatalogReportWriterTest runs that witness once per batch).
     * Under the override the scoped entry is held to the catalog's section rendered in the override's own state
     * (KernelSpecContract caches sections per coverage-sweep state, and the override is an input of it): the section
     * table renders the same section whatever the state, so that it is the whole report's slice is the same witness,
     * and the whole report (976 s cold in k13g-r2) is never rendered under the override for it.
     */
    @Test
    void theSectionScopedLegalizationReportIsTheFullReportsSectionByteForByte() {
        String scopedWithoutOverride = Nd4j.getNativeOps().kernelSpecDeviceTypeLegalizationReport();
        assertTrue(scopedWithoutOverride.startsWith("DEVICE_TYPE_LEGALIZATION")
                        && !scopedWithoutOverride.startsWith("DEVICE_TYPE_LEGALIZATION_ERROR"),
                "without an override: the section-scoped report is not the legalization section:\n"
                        + scopedWithoutOverride);
        assertEquals(KernelSpecContract.catalogSectionReport("device_type_legalization"), scopedWithoutOverride,
                "without an override: the catalog's device_type_legalization section differs from the section-scoped "
                        + "report");
        try (DeviceProfileOverride scope = DeviceProfileOverride.scope(VULKAN_WITHOUT_FP64_INT64)) {
            String scoped = Nd4j.getNativeOps().kernelSpecDeviceTypeLegalizationReport();
            String context = "under " + scope.requested();
            assertTrue(scoped.startsWith("DEVICE_TYPE_LEGALIZATION")
                            && !scoped.startsWith("DEVICE_TYPE_LEGALIZATION_ERROR"),
                    context + ": the section-scoped report is not the legalization section:\n" + scoped);
            assertEquals(KernelSpecContract.catalogSectionReport("device_type_legalization"), scoped,
                    context + ": the catalog's device_type_legalization section differs from the section-scoped report");
        }
    }

    /** " group=nus group=nus" as group -> microseconds, in report order. */
    private static Map<String, Long> groupMicroseconds(String text) {
        Map<String, Long> microseconds = new LinkedHashMap<>();
        for (String entry : text.trim().split(" ")) {
            int equals = entry.indexOf('=');
            microseconds.put(entry.substring(0, equals),
                    Long.parseLong(entry.substring(equals + 1, entry.length() - "us".length())));
        }
        return microseconds;
    }

    private static String legalizationDefects() {
        StringBuilder lines = new StringBuilder();
        for (String line : Nd4j.getNativeOps().kernelSpecCatalogRegistrationReport().split("\n")) {
            if (line.contains("[DEVICE_TYPE_LEGALIZATION]")) lines.append(line).append('\n');
        }
        return lines.toString();
    }

    /** One device's expected policy row: the legalizations and the types its engine's lowering gives it. */
    private static final class Expectation {
        final String engine;
        final String device;
        final List<String> legalizes;
        final List<String> notLegalizes;
        final List<String> admits;
        final List<String> notAdmits;

        Expectation(String engine, String device, String[] legalizes, String[] notLegalizes, String[] admits,
                    String[] notAdmits) {
            this.engine = engine;
            this.device = device;
            this.legalizes = Arrays.asList(legalizes);
            this.notLegalizes = Arrays.asList(notLegalizes);
            this.admits = Arrays.asList(admits);
            this.notAdmits = Arrays.asList(notAdmits);
        }

        @Override
        public String toString() {
            return engine + " " + device;
        }
    }

    static Stream<Expectation> expectations() {
        String[] none = new String[0];
        String[] soft = {"FP64_SOFT_EXACT"};
        String[] softAndFp8 = {"FP64_SOFT_EXACT", "FP8_WIDEN_NARROW"};
        String[] fp8 = {"FP8_WIDEN_NARROW"};
        String[] doubleOnly = {"DOUBLE"};
        String[] doubleAndFp8 = {"DOUBLE", "FLOAT8", "FLOAT8_E5M2"};
        String[] fp8Types = {"FLOAT8", "FLOAT8_E5M2"};
        return Stream.of(
                // Xe-LP and Xe-HPG have no FP64 hardware: DOUBLE is the exact soft binary64. Xe-HPC computes it natively.
                new Expectation(LEVEL_ZERO_ENGINE, "levelzero:xe-lp", soft, none, doubleOnly, none),
                new Expectation(LEVEL_ZERO_ENGINE, "levelzero:xe-hpg", soft, none, doubleOnly, none),
                new Expectation(LEVEL_ZERO_ENGINE, "levelzero:xe-hpc", none, soft, none, doubleOnly),
                // The flushing tier of each class differs from its native tier only in DENORM (ADR-0191 phase 7),
                // so FP64 decides the same legalization.
                new Expectation(LEVEL_ZERO_ENGINE, "levelzero:xe-lp-ftz", soft, none, doubleOnly, none),
                new Expectation(LEVEL_ZERO_ENGINE, "levelzero:xe-hpg-ftz", soft, none, doubleOnly, none),
                new Expectation(LEVEL_ZERO_ENGINE, "levelzero:xe-hpc-ftz", none, soft, none, doubleOnly),
                // A TPU has no f64 unit and no FP8 type that reproduces native's: both are legalized.
                new Expectation(STABLEHLO_ENGINE, "tpu:v4", softAndFp8, none, doubleAndFp8, none),
                new Expectation(STABLEHLO_ENGINE, "tpu:v5e", softAndFp8, none, doubleAndFp8, none),
                // Metal has no f64 and MLX has no FP8 dtype; MLX's CPU backend has f64 and still has no FP8 dtype.
                new Expectation(MLX_ENGINE, METAL_PROFILE, softAndFp8, none, doubleAndFp8, none),
                // MLX rejects float64 on every GPU stream (mlx/array.cpp), its CUDA backend included, whatever
                // the CUDA part itself computes: DOUBLE is the exact soft binary64 there too.
                new Expectation(MLX_ENGINE, MLX_CUDA_PROFILE, softAndFp8, none, doubleAndFp8, none),
                new Expectation(MLX_ENGINE, MLX_CPU_PROFILE, fp8, soft, fp8Types, doubleOnly),
                // Vulkan: profile.fp64 is the hardware shaderFloat64 fact, so the desktop sample (which has it)
                // legalizes nothing for DOUBLE and the mobile/portability parts (Mali, Adreno, MoltenVK: no
                // shaderFloat64, no shaderInt64) run the exact soft binary64 -- and every sample's 16-bit storage
                // rides the packed words (no sample claims storageBuffer16BitAccess) and its bytes the packed byte
                // storage where the fact is absent (desktop has it, the mobile tiers do not).
                new Expectation(VULKAN_ENGINE, "vulkan:desktop",
                        new String[]{"FP16_WIDEN_NARROW", "STORAGE16_PACKED", "FP8_WIDEN_NARROW"},
                        new String[]{"FP64_SOFT_EXACT", "INT64_WORD_PAIR", "STORAGE8_PACKED"},
                        new String[]{"HALF", "INT16", "UINT16", "BFLOAT16", "FLOAT8", "FLOAT8_E5M2"},
                        new String[]{"DOUBLE", "INT64", "UINT64"}),
                new Expectation(VULKAN_ENGINE, "vulkan:mali",
                        new String[]{"FP64_SOFT_EXACT", "INT64_WORD_PAIR", "STORAGE8_PACKED", "STORAGE16_PACKED",
                                "FP8_WIDEN_NARROW", "FP16_WIDEN_NARROW"},
                        none,
                        new String[]{"DOUBLE", "INT64", "UINT64", "BOOL", "INT8", "UINT8", "INT16", "UINT16",
                                "BFLOAT16", "HALF", "FLOAT8", "FLOAT8_E5M2"},
                        none),
                new Expectation(VULKAN_ENGINE, "vulkan:adreno",
                        new String[]{"FP64_SOFT_EXACT", "INT64_WORD_PAIR", "STORAGE8_PACKED", "STORAGE16_PACKED",
                                "FP8_WIDEN_NARROW", "FP16_WIDEN_NARROW"},
                        none,
                        new String[]{"DOUBLE", "INT64", "UINT64", "BOOL", "INT8", "UINT8", "INT16", "UINT16",
                                "BFLOAT16", "HALF", "FLOAT8", "FLOAT8_E5M2"},
                        none),
                new Expectation(VULKAN_ENGINE, "vulkan:moltenvk",
                        new String[]{"FP64_SOFT_EXACT", "INT64_WORD_PAIR", "STORAGE8_PACKED", "STORAGE16_PACKED",
                                "FP8_WIDEN_NARROW", "FP16_WIDEN_NARROW"},
                        none,
                        new String[]{"DOUBLE", "INT64", "UINT64", "BOOL", "INT8", "UINT8", "INT16", "UINT16",
                                "BFLOAT16", "HALF", "FLOAT8", "FLOAT8_E5M2"},
                        none));
    }

    /**
     * Per lane and canonical device: the policy converts exactly what the device lacks natively and
     * the engine's lowering carries, and says so in the report. A device that holds a type natively
     * converts nothing (its row is absent or does not list the legalization), so the soft binary64
     * is never applied where f64 hardware computes DOUBLE.
     */
    @ParameterizedTest(name = "{0}")
    @MethodSource("expectations")
    void aDeviceLegalizesWhatItsEngineDeclaresAndLacksNatively(Expectation expected) {
        String report = catalogReport();
        List<String> devices = profileDevicesOf(report, expected.engine);
        assumeTrue(devices != null, "the '" + expected.engine + "' lane is not registered in this artifact");
        assertTrue(devices.contains(expected.device), "the " + expected.engine + " lane's coverage census is evaluated "
                + "under " + devices + ", not " + expected.device);
        Legalization row = legalizationsOf(report, expected.engine).get(expected.device);
        List<String> legalizes = row == null ? new ArrayList<String>() : row.legalizes;
        List<String> admits = row == null ? new ArrayList<String>() : row.admits;
        for (String name : expected.legalizes) {
            assertTrue(legalizes.contains(name), expected + " must legalize " + name + "; it legalizes " + legalizes);
        }
        for (String name : expected.notLegalizes) {
            assertFalse(legalizes.contains(name), expected + " holds the capability " + name + " stands in for, "
                    + "so it converts nothing; it legalizes " + legalizes);
        }
        for (String type : expected.admits) {
            assertTrue(admits.contains(type), expected + " must admit " + type + " through its legalization; it admits "
                    + admits);
        }
        for (String type : expected.notAdmits) {
            assertFalse(admits.contains(type), expected + " holds " + type + " natively, so a legalization does not "
                    + "admit it; it admits " + admits);
        }
    }

    // ── census: nothing declined for a limit the lowering handles ────────────────────────────────────

    /**
     * A device or vendor limit is handled in the lowering: no coverage cell of any lane declines
     * with {@code DEVICE_LIMIT:<capability>} for a capability that lane's engine legalizes on that
     * device. (A device that lacks a capability its engine does not legalize still declines, and
     * says which.)
     */
    @Test
    void noCensusCellDeclinesForACapabilityItsEngineLegalizes() {
        String report = catalogReport();
        Map<String, List<String>> legalizedBy = new LinkedHashMap<>();
        Matcher rows = DEVICE_TYPE_LEGALIZATION_ROW.matcher(report);
        while (rows.find()) legalizedBy.put(rows.group(1) + " " + rows.group(2), csv(rows.group(3)));
        assumeTrue(!legalizedBy.isEmpty(), "no engine of this artifact legalizes a device type");
        List<String> declined = new ArrayList<>();
        int judged = 0;
        for (Cell cell : cellsOf(report, null)) {
            Matcher limit = DEVICE_LIMIT_CAUSE.matcher(cell.cause);
            if (!limit.find()) continue;
            judged++;
            String legalization = LEGALIZATION_OF_CAPABILITY.get(limit.group(1));
            List<String> legalized = legalizedBy.get(cell.engine + " " + cell.device);
            if (legalization != null && legalized != null && legalized.contains(legalization)) {
                declined.add(cell.describe());
            }
        }
        assertTrue(declined.isEmpty(), "cells declined for a capability their engine legalizes on that device ("
                + judged + " DEVICE_LIMIT cells judged): " + declined);
    }

    /**
     * Every device that has no f64 and whose engine carries the soft binary64 admits DOUBLE cells,
     * and no DOUBLE cell is declined for the missing FP64 capability. Covers each registered lane's
     * canonical devices (MLX on Metal, StableHLO on a TPU, Level Zero below Xe-HPC).
     */
    @Test
    void everyDeviceWithoutFp64ThatHasTheSoftBinary64AdmitsDoubleCells() {
        String report = catalogReport();
        List<String> problems = new ArrayList<>();
        int devicesChecked = 0;
        for (String engine : Arrays.asList(MLX_ENGINE, STABLEHLO_ENGINE, LEVEL_ZERO_ENGINE)) {
            if (profileDevicesOf(report, engine) == null) continue;
            List<Cell> cells = cellsOf(report, engine);
            for (Map.Entry<String, Legalization> entry : legalizationsOf(report, engine).entrySet()) {
                if (!entry.getValue().legalizes.contains("FP64_SOFT_EXACT")) continue;
                devicesChecked++;
                int admitted = 0;
                for (Cell cell : cells) {
                    if (!cell.device.equals(entry.getKey()) || !"F64".equals(cell.dtype)) continue;
                    if (cell.admitted()) admitted++;
                    Matcher limit = DEVICE_LIMIT_CAUSE.matcher(cell.cause);
                    if (limit.find() && "FP64".equals(limit.group(1))) problems.add(cell.describe());
                }
                if (admitted == 0) {
                    problems.add(engine + " " + entry.getKey() + " legalizes FP64_SOFT_EXACT but admits no DOUBLE cell");
                }
            }
        }
        assumeTrue(devicesChecked > 0, "no lane of this artifact has a canonical device without FP64 that carries the "
                + "soft binary64");
        assertTrue(problems.isEmpty(), "DOUBLE must be admitted, exactly, on every device that lacks f64: " + problems);
    }

    // ── census: the Metal float extrema ──────────────────────────────────────────────────────────────

    /**
     * Metal flushes subnormals in its float comparisons, so MLX's library MAX / MIN / ARGMAX /
     * ARGMIN would compare them equal to zero. The lane's fold decides those comparisons on the
     * operands' monotone integer key instead (an integer compare no float environment flushes;
     * every NaN takes the extreme key, +0 and -0 share one), so under the Metal profile no cell is
     * declined for the device's flush, and the four extrema rows are admitted for FLOAT32 on Metal
     * exactly as on MLX's CPU backend.
     */
    @Test
    void metalFloatExtremaFoldsAreAdmittedOnTheOrderKeyNotDeclinedForTheDeviceFlush() {
        String report = catalogReport();
        List<String> devices = profileDevicesOf(report, MLX_ENGINE);
        assumeTrue(devices != null, "the 'mlx' lane is not registered in this artifact");
        assertTrue(devices.contains(METAL_PROFILE) && devices.contains(MLX_CUDA_PROFILE)
                        && devices.contains(MLX_CPU_PROFILE),
                "the mlx lane's canonical profiles are " + devices);
        List<Cell> cells = cellsOf(report, MLX_ENGINE);
        List<String> flushed = new ArrayList<>();
        for (Cell cell : cells) {
            if (cell.reason.contains(FLUSHING_LIBRARY_FOLD)) flushed.add(cell.describe());
        }
        assertTrue(flushed.isEmpty(), "a float extrema fold compared in the MLX library on a flushing device instead of "
                + "on the monotone key: " + flushed);
        for (String device : Arrays.asList(METAL_PROFILE, MLX_CUDA_PROFILE, MLX_CPU_PROFILE)) {
            for (String row : Arrays.asList("reduce_max", "reduce_min", "argmax", "argmin")) {
                // argmax / argmin write the output type their call names (a D_ARG), so the census keys their cells
                // <base>><output> (KernelLaneCoverage.cpp nativeCoverageCellKey): FLOAT32 at the default INT64 index.
                String key = row.startsWith("arg") ? "F32>I64" : "F32";
                Cell cell = cellOf(cells, device, row, key);
                assertNotNull(cell, "no COVERAGE_PROFILE cell for " + MLX_ENGINE + " " + device + " " + row + " " + key);
                assertTrue(cell.admitted(), "the " + row + " FLOAT32 fold must be admitted on " + device + ": "
                        + cell.describe());
            }
        }
    }

    // ── census: MOMENTS ──────────────────────────────────────────────────────────────────────────────

    /**
     * The MOMENTS pass -- the coupled (n, mean, M2) fold behind moments, reduce_variance,
     * reduce_stdev, the SummaryStats ops and layer_norm_bp -- is carried by MLX (an ordered region
     * seeded with native's online Welford association, on its CPU backend and on a GPU stream
     * alike) and by StableHLO (the central expansion): no cell of either lane is declined for a
     * missing coupled-fold coverage, and the variance and standard-deviation rows are admitted for
     * FLOAT32 on every canonical device.
     */
    @Test
    void momentsRowsAreAdmittedByMlxAndStableHlo() {
        String report = catalogReport();
        int lanes = 0;
        List<String> problems = new ArrayList<>();
        for (String engine : Arrays.asList(MLX_ENGINE, STABLEHLO_ENGINE)) {
            List<String> devices = profileDevicesOf(report, engine);
            if (devices == null) continue;
            lanes++;
            List<Cell> cells = cellsOf(report, engine);
            for (Cell cell : cells) {
                if (cell.reason.contains(COUPLED_MOMENTS_DECLINE)) problems.add(cell.describe());
            }
            for (String device : devices) {
                for (String row : Arrays.asList("reduce_variance", "reduce_stdev")) {
                    Cell cell = cellOf(cells, device, row, "F32");
                    if (cell == null) {
                        problems.add("no " + engine + " " + device + " " + row + " F32 cell");
                    } else if (!cell.admitted()) {
                        problems.add(cell.describe());
                    }
                }
            }
        }
        assumeTrue(lanes > 0, "neither the 'mlx' nor the 'stablehlo' lane is registered in this artifact");
        assertTrue(problems.isEmpty(), "MOMENTS must be admitted, never declined for the coupled fold: " + problems);
    }

    /**
     * The reference lane's MOMENTS pass against native: {@code reduce_variance} through
     * {@code evaluateOnReferenceLane} (whole and streamed, required to agree) is bit-identical to
     * the row's own native execution for FLOAT32 and DOUBLE -- the association the MLX and
     * StableHLO lanes reproduce.
     */
    @Test
    void theReferenceLaneMomentsPassMatchesNative() {
        String report = Nd4j.getNativeOps().kernelSpecPrimitiveConformanceReport();
        List<String> cells = new ArrayList<>();
        for (String line : report.split("\n")) {
            if (line.startsWith("PRIMITIVE_CELL REDUCE_MOMENTS:reduce_variance ")) cells.add(line);
        }
        assertFalse(cells.isEmpty(), "the primitive conformance report has no REDUCE_MOMENTS probe:\n"
                + reportLines(report, "PRIMITIVE_CELL"));
        for (String line : cells) {
            assertTrue(line.endsWith(" both MATCH"), "the reference lane's MOMENTS pass differs from native: " + line);
        }
    }

    /** The report grammars the tests above read, held on a synthetic report so a format drift cannot make them vacuous. */
    @Test
    void theReportParsersReadTheNativeLineGrammar() {
        String report = "COVERAGE_LANE_PROFILES mlx mlx:apple-m mlx:cpu\n"
                + "COVERAGE_PROFILE mlx mlx:apple-m reduce_max F32 CENTRAL_TYPED_ADMISSION\n"
                + "COVERAGE_PROFILE mlx mlx:cpu erf F64 DECLINE DEVICE_LIMIT:FP64 mlx cannot hold DOUBLE storage\n"
                + "DEVICE_TYPE_LEGALIZATION engine=mlx device=mlx:apple-m legalizes=[FP64_SOFT_EXACT,FP8_WIDEN_NARROW] "
                + "admits=[DOUBLE,FLOAT8,FLOAT8_E5M2]\n"
                + "DEVICE_TYPE_LEGALIZATION engines=1 profiles=2 legalizing=1\n"
                + "DEVICE_TYPE_LEGALIZATION_SELF_CHECK groups=policy,wordPair,packedStorage,softFloat64,softFloat32,monotoneKey "
                + "defects=0\n"
                + "DEVICE_TYPE_LEGALIZATION_SELF_CHECK_TIMING wordPair=12us softFloat32=3456us total=3468us\n";
        assertEquals(Arrays.asList("mlx:apple-m", "mlx:cpu"), profileDevicesOf(report, "mlx"));
        assertNull(profileDevicesOf(report, "levelzero"));
        List<Cell> cells = cellsOf(report, "mlx");
        assertEquals(2, cells.size());
        assertTrue(cellOf(cells, "mlx:apple-m", "reduce_max", "F32").admitted());
        Cell declined = cellOf(cells, "mlx:cpu", "erf", "F64");
        assertEquals("DECLINE", declined.verdict);
        assertEquals("DEVICE_LIMIT:FP64", declined.cause);
        assertEquals("mlx cannot hold DOUBLE storage", declined.reason);
        Legalization row = legalizationsOf(report, "mlx").get(METAL_PROFILE);
        assertEquals(Arrays.asList("FP64_SOFT_EXACT", "FP8_WIDEN_NARROW"), row.legalizes);
        assertEquals(Arrays.asList("DOUBLE", "FLOAT8", "FLOAT8_E5M2"), row.admits);
        Matcher receipt = SELF_CHECK_ROW.matcher(report);
        assertTrue(receipt.find());
        assertEquals(SELF_CHECK_GROUPS, csv(receipt.group(1)));
        assertEquals("0", receipt.group(2));
        Matcher timing = SELF_CHECK_TIMING_ROW.matcher(report);
        assertTrue(timing.find());
        Map<String, Long> microseconds = groupMicroseconds(timing.group(1));
        assertEquals(Arrays.asList("wordPair", "softFloat32"), new ArrayList<>(microseconds.keySet()));
        assertEquals(Long.valueOf(3456L), microseconds.get("softFloat32"));
        assertEquals("3468", timing.group(2));
        Matcher limit = DEVICE_LIMIT_CAUSE.matcher(declined.cause);
        assertTrue(limit.find());
        assertEquals("FP64", limit.group(1));
    }

    // ── execution on the MLX lane ────────────────────────────────────────────────────────────────────

    private static Boolean mlxLane;

    /** Whether the MLX lane is compiled into this binary and reports available (the probe the other MLX lane tests use). */
    private static synchronized boolean mlxLaneAvailable() {
        if (mlxLane == null) mlxLane = probeMlxLane();
        return mlxLane;
    }

    private static boolean probeMlxLane() {
        boolean enabled = InferenceSession.isDynamicShapePlanEnabled();
        InferenceSession.setDynamicShapePlanEnabled(true);
        try (SameDiff sd = SameDiff.create()) {
            SDVariable x = sd.placeHolder("x", DataType.FLOAT, 4, 4);
            SDVariable y = sd.placeHolder("y", DataType.FLOAT, 4, 4);
            x.add(y).rename("out");
            sd.setOutputs("out");
            sd.setGraphExecutionMode(GraphExecutionMode.AUTO);
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);
            Map<String, INDArray> probe = new LinkedHashMap<>();
            probe.put("x", Nd4j.rand(DataType.FLOAT, 4, 4));
            probe.put("y", Nd4j.rand(DataType.FLOAT, 4, 4));
            sd.output(probe, "out");
            DspHandle handle = sd.dsp();
            if (!handle.isCompiled()) return false;
            handle.setBackendPriority(MLX);
            return handle.availableBackends().contains(MLX);
        } finally {
            InferenceSession.setDynamicShapePlanEnabled(enabled);
        }
    }

    private static boolean appleSilicon() {
        String os = System.getProperty("os.name", "");
        String arch = System.getProperty("os.arch", "");
        return os.toLowerCase().contains("mac") && (arch.equalsIgnoreCase("aarch64") || arch.equalsIgnoreCase("arm64"));
    }

    private static Map<String, INDArray> dupAll(Map<String, INDArray> outputs) {
        Map<String, INDArray> copy = new LinkedHashMap<>();
        for (Map.Entry<String, INDArray> entry : outputs.entrySet()) copy.put(entry.getKey(), entry.getValue().dup());
        return copy;
    }

    /** Native eager reference: DSP disabled and helpers disabled (the test's setUp), the op's own native body. */
    private static Map<String, INDArray> runEager(SameDiff sd, Map<String, INDArray> inputs, String... outputs) {
        boolean enabled = InferenceSession.isDynamicShapePlanEnabled();
        InferenceSession.setDynamicShapePlanEnabled(false);
        try {
            return dupAll(sd.output(inputs, outputs));
        } finally {
            InferenceSession.setDynamicShapePlanEnabled(enabled);
        }
    }

    /** One execution of a graph pinned to the MLX lane: its outputs and what the lane reports having compiled. */
    private static final class PinnedRun {
        final Map<String, INDArray> outputs;
        final String audit;

        PinnedRun(Map<String, INDArray> outputs, String audit) {
            this.outputs = outputs;
            this.audit = audit;
        }

        /** The segment's ops were all compiled in the lane: none ran as a native supplier. */
        boolean compiledInTheLane() {
            return audit != null && audit.contains("\"wasCompiled\":true") && !audit.contains("\"isNativeHandled\":true");
        }
    }

    /**
     * Pins segment 0 to the MLX lane (not AUTO, so {@code segmentCompiledBackend} names this lane),
     * settles until the lane has proven it executed, and returns that execution's outputs.
     */
    private static PinnedRun runMlxPinned(String context, SameDiff sd, Map<String, INDArray> inputs, String... outputs) {
        InferenceSession.setDynamicShapePlanEnabled(true);
        sd.setGraphExecutionMode(GraphExecutionMode.AUTO);
        sd.setDspAutoCompileEnabled(true);
        sd.setDspNativeAutoCompileEnabled(true);
        sd.output(inputs, outputs);

        DspHandle handle = sd.dsp();
        DspPlanCompilation.requireCompiled(handle, context + " warm-up");
        BackendPlanManager.setSegmentBackendOverride(handle.getNativePlanHandle(), 0, MLX);
        handle.invalidateSegmentCache(0);

        Map<String, INDArray> actual = DspPlanCompilation.executeUntilLaneExecuted(handle,
                () -> dupAll(sd.output(inputs, outputs)), context + " settle after override");
        String compiled = handle.segmentCompiledBackend(0);
        assertTrue(compiled != null && compiled.contains(MLX),
                context + ": segment 0 was not compiled by " + MLX + ", was " + compiled);
        return new PinnedRun(actual, handle.segmentCompilationAudit(0));
    }

    // ── raw-bit comparison ───────────────────────────────────────────────────────────────────────────

    /** The equal-width integer type {@link BitCast} reinterprets a floating storage as; null for an integer or BOOL. */
    private static DataType bitcastTargetFor(DataType type) {
        switch (type) {
            case DOUBLE:
                return DataType.INT64;
            case FLOAT:
                return DataType.INT32;
            case HALF:
            case BFLOAT16:
                return DataType.UINT16;
            case FLOAT8:
            case FLOAT8_E5M2:
                return DataType.UINT8;
            default:
                return null;
        }
    }

    /** {@code array}'s raw storage bits element by element, as exact integers. */
    private static long[] rawBits(INDArray array) {
        INDArray flat = array.dup().reshape(-1);
        int n = (int) flat.length();
        long[] bits = new long[n];
        DataType target = bitcastTargetFor(array.dataType());
        if (target == null) {
            for (int i = 0; i < n; i++) bits[i] = flat.getLong(i);
            return bits;
        }
        INDArray out = Nd4j.create(target, n);
        Nd4j.exec(new BitCast(flat, target, out));
        for (int i = 0; i < n; i++) bits[i] = out.getLong(i);
        return bits;
    }

    /**
     * {@code array}'s elements widened to DOUBLE when it holds a float type, for the parity oracle; null for an integer
     * or BOOL type, whose words are its values. The widening is exact on every finite value and infinity, and a NaN on
     * every NaN. A NaN is judged by ADR-0154's Rule 1: the lane's element must be a NaN too, of any payload and sign,
     * at every float type (FP8, HALF, BFLOAT16, FLOAT, DOUBLE). That covers conversions and max / min, whose NaN words
     * the earlier EXACT rule pinned. Native's arithmetic is the plain C++ operation, so its NaN is the instruction's:
     * x86 returns the first source's NaN when both operands are NaNs, and C++ fixes neither operand as the first source
     * of a commutative operation (proc-599: +qNaN * -qNaN gave native 0x7FF8000000000000 and MLX's float64 multiply
     * 0xFFF8000000000000). Every non-NaN element stays bit for bit.
     */
    private static double[] floatValues(INDArray array) {
        if (!array.dataType().isFPType()) return null;
        return array.castTo(DataType.DOUBLE).dup().reshape(-1).data().asDouble();
    }

    /** How many differing elements one row's report spells out; the count covers all of them. */
    private static final int SHOWN_DIFFERENCES = 32;

    /**
     * Empty when {@code actual} is {@code expected} under the parity oracle: every element's word, except that a NaN
     * matches any NaN ({@link #floatValues}). Otherwise every differing element is counted,
     * and the first {@link #SHOWN_DIFFERENCES} are listed with native's and the lane's bits and the bits each operand of
     * the output's length (an elementwise row's x and y) holds there, so one difference never hides the next.
     */
    private static String mismatch(String context, INDArray expected, INDArray actual, Map<String, INDArray> inputs) {
        if (actual == null) return context + ": the lane returned no output";
        if (expected.dataType() != actual.dataType()) {
            return context + ": output type " + actual.dataType() + ", native " + expected.dataType();
        }
        if (!Arrays.equals(expected.shape(), actual.shape())) {
            return context + ": output shape " + Arrays.toString(actual.shape()) + ", native " + Arrays.toString(expected.shape());
        }
        long[] native_ = rawBits(expected);
        long[] lane = rawBits(actual);
        final double[] nativeValues = floatValues(expected);
        final double[] laneValues = floatValues(actual);
        // The operands an elementwise row reads at each output position: every input of the output's length.
        List<String> operandNames = new ArrayList<>();
        List<long[]> operandBits = new ArrayList<>();
        for (Map.Entry<String, INDArray> input : inputs.entrySet()) {
            if (input.getValue() == null || input.getValue().length() != native_.length) continue;
            operandNames.add(input.getKey());
            operandBits.add(rawBits(input.getValue()));
        }
        int differing = 0;
        StringBuilder shown = new StringBuilder();
        for (int i = 0; i < native_.length; i++) {
            String difference;
            final ElementParity parity = nativeValues == null ? ElementParity.FINITE
                    : specialValueParity(nativeValues[i], laneValues[i]);
            if (parity == ElementParity.AGREE) {
                continue;
            } else if (parity == ElementParity.DIFFER) {
                difference = String.format("native 0x%X, lane 0x%X (a NaN matches only a NaN, an infinity only itself)",
                        native_[i], lane[i]);
            } else if (native_[i] != lane[i]) {
                difference = String.format("native 0x%X, lane 0x%X", native_[i], lane[i]);
            } else {
                continue;
            }
            if (++differing > SHOWN_DIFFERENCES) continue;
            shown.append("\n    element ").append(i).append(": ").append(difference);
            for (int k = 0; k < operandNames.size(); k++) {
                shown.append(String.format(" %s=0x%X", operandNames.get(k), operandBits.get(k)[i]));
            }
        }
        if (differing == 0) return "";
        return String.format("%s: %d of %d element(s) differ%s:", context, differing, native_.length,
                differing > SHOWN_DIFFERENCES ? " (first " + SHOWN_DIFFERENCES + " listed)" : "") + shown;
    }

    /**
     * Runs a graph on native eager and pinned to the MLX lane and records every difference. When
     * {@code inLaneOnly}, a segment with any op run as a native supplier is a difference too.
     */
    private static void checkRow(String context, Supplier<SameDiff> graph, Map<String, INDArray> inputs,
                                 String[] outputs, boolean inLaneOnly, List<String> failures) {
        Map<String, INDArray> expected;
        try (SameDiff eager = graph.get()) {
            expected = runEager(eager, inputs, outputs);
        }
        try (SameDiff sd = graph.get()) {
            PinnedRun run = runMlxPinned(context, sd, inputs, outputs);
            for (String output : outputs) {
                String difference = mismatch(context + " output '" + output + "'", expected.get(output),
                        run.outputs.get(output), inputs);
                if (!difference.isEmpty()) failures.add(difference);
            }
            if (inLaneOnly && !run.compiledInTheLane()) {
                failures.add(context + ": the segment must be compiled in the lane with no native supplier; audit=" + run.audit);
            }
        } catch (AssertionError laneFailure) {
            failures.add(context + ": " + laneFailure.getMessage());
        }
    }

    private static void assertNoFailures(String what, List<String> failures) {
        assertTrue(failures.isEmpty(), what + ": " + failures.size() + " row(s) differ from native:\n"
                + String.join("\n", failures));
    }

    // ── MOMENTS rows ─────────────────────────────────────────────────────────────────────────────────

    private enum MomentsCase {
        VARIANCE_CORRECTED, VARIANCE_POPULATION, STD_CORRECTED, STD_POPULATION, MOMENTS_PAIR
    }

    /**
     * Reduced extents either side of the ordered fold's unroll bound (16): unrolled, and the lane's scan beyond it.
     * 17 and 64 are the bounded-loop iterations the soft DOUBLE loop runs on the device (loopKernel) once past the
     * bound.
     */
    private static final long[] MOMENTS_EXTENTS = {2, 15, 16, 17, 33, 64, 100};
    private static final long MOMENTS_ROWS = 3;

    private static String[] momentsOutputs(MomentsCase c) {
        return c == MomentsCase.MOMENTS_PAIR ? new String[] {"mean", "var"} : new String[] {"out"};
    }

    private static SameDiff momentsGraph(MomentsCase c, DataType type, long extent) {
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", type, MOMENTS_ROWS, extent);
        switch (c) {
            case VARIANCE_CORRECTED:
                sd.variance("out", x, true, 1);
                break;
            case VARIANCE_POPULATION:
                sd.variance("out", x, false, 1);
                break;
            case STD_CORRECTED:
                x.std("out", true, 1);
                break;
            case STD_POPULATION:
                x.std("out", false, 1);
                break;
            case MOMENTS_PAIR:
                sd.math().moments(new String[] {"mean", "var"}, x, new long[] {1}, false);
                break;
            default:
                throw new IllegalArgumentException("unhandled case " + c);
        }
        sd.setOutputs(momentsOutputs(c));
        return sd;
    }

    /**
     * MOMENTS on the MLX lane against native, FLOAT and DOUBLE: the coupled (n, mean, M2) fold is
     * the lane's ordered region in native's online Welford association, so the variance, the
     * standard deviation (with and without Bessel's correction) and the (mean, variance) pair
     * agree bit for bit across extents on both sides of the region's unroll bound.
     */
    @ParameterizedTest(name = "{0}")
    @EnumSource(MomentsCase.class)
    void mlxMomentsRowsMatchNativeBitForBit(MomentsCase c) {
        assumeTrue(mlxLaneAvailable(), MLX_ABSENT);
        List<String> failures = new ArrayList<>();
        for (DataType type : new DataType[] {DataType.FLOAT, DataType.DOUBLE}) {
            for (long extent : MOMENTS_EXTENTS) {
                final DataType rowType = type;
                final long rowExtent = extent;
                Nd4j.getRandom().setSeed(4000 + extent);
                Map<String, INDArray> inputs = new LinkedHashMap<>();
                inputs.put("x", Nd4j.rand(rowType, MOMENTS_ROWS, rowExtent).subi(0.5).muli(200.0));
                checkRow(c + " " + rowType + " extent " + rowExtent, () -> momentsGraph(c, rowType, rowExtent), inputs,
                        momentsOutputs(c), false, failures);
            }
        }
        assertNoFailures("MOMENTS rows on " + MLX, failures);
    }

    // ── DOUBLE and INT64 rows ────────────────────────────────────────────────────────────────────────

    private enum ValueOp {
        ADD, SUB, MUL, DIV, SQRT, NEG, SUM, MAX, MIN
    }

    /** Finite values of mixed magnitude and rounding behaviour: a sum over them depends on the fold's association. */
    private static final double[] DOUBLE_SUM_CORPUS = {
            0.1, 0.2, 0.30000000000000004, 1.0 / 3.0, Math.PI, -Math.E, 1.0e-310, 9007199254740993.0,
            4503599627370497.5, 1.0000000000000002, 0.9999999999999999, 123456789.123456789, -987654321.987654321,
            1.0e100, -1.0e-100, 6.02214076e23, 2.0, 3.0, 0.5, -0.0, 0.0, Double.MIN_VALUE, -1.0e100, 1.0e-16};

    private static final String PARITY_CORPUS_PREFIX = "DEVICE_PARITY_CORPUS kind=";

    /**
     * The host self-check's binary64 corpus (DeviceTypeLegalization.cpp's buildSoftCorpus), exported through the
     * catalog report's DEVICE_PARITY_CORPUS rows: {@code kind=values} is the specials then the pseudo-random patterns
     * of every kind, {@code kind=specials} the edge values alone (both zeros, +-1/+-2/+-0.5, +-infinity, quiet and
     * signaling NaNs, the subnormals and first binade, the extremes, the tie bases). One corpus with the host
     * self-check, never a second one: the Java rows and the reference the self-check proved cannot drift. The rows are
     * part of the DEVICE_TYPE_LEGALIZATION section (the registration report formats the registration issues alone),
     * so they are read from the same cached report as every other DEVICE_TYPE_LEGALIZATION row here.
     */
    private static double[] hostParityCorpus(String kind) {
        for (String line : catalogReport().split("\n")) {
            if (!line.startsWith(PARITY_CORPUS_PREFIX + kind + " words=")) continue;
            String[] words = line.substring((PARITY_CORPUS_PREFIX + kind + " words=").length()).trim().split(",");
            double[] values = new double[words.length];
            for (int i = 0; i < words.length; i++) {
                // DeviceTypeLegalization.cpp's hexWord writes "0x%016llx": the radix-16 parse takes the digits after it.
                String word = words[i].trim();
                if (word.startsWith("0x") || word.startsWith("0X")) word = word.substring(2);
                values[i] = Double.longBitsToDouble(Long.parseUnsignedLong(word, 16));
            }
            return values;
        }
        throw new IllegalStateException("the catalog report carries no DEVICE_PARITY_CORPUS kind=" + kind
                + " row: the host self-check corpus export is missing");
    }

    private static final long[] LONG_CORPUS = {
            0L, 1L, -1L, 2147483647L, 2147483648L, -2147483648L, -2147483649L, 4294967295L, 4294967296L,
            9007199254740993L, -9007199254740993L, Long.MAX_VALUE, Long.MIN_VALUE, Long.MAX_VALUE - 1L,
            3037000500L, -3037000499L, 0x00000000FFFFFFFFL, 0x7FFFFFFF00000000L, 0x0123456789ABCDEFL,
            -0x0123456789ABCDEFL};

    private static double[] rotated(double[] values, int by) {
        double[] out = new double[values.length];
        for (int i = 0; i < values.length; i++) out[i] = values[(i + by) % values.length];
        return out;
    }

    private static long[] rotated(long[] values, int by) {
        long[] out = new long[values.length];
        for (int i = 0; i < values.length; i++) out[i] = values[(i + by) % values.length];
        return out;
    }

    private static boolean binary(ValueOp op) {
        return op == ValueOp.ADD || op == ValueOp.SUB || op == ValueOp.MUL || op == ValueOp.DIV;
    }

    private static SameDiff valueGraph(ValueOp op, DataType type, int length) {
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", type, length);
        SDVariable y = binary(op) ? sd.placeHolder("y", type, length) : null;
        switch (op) {
            case ADD:
                x.add("out", y);
                break;
            case SUB:
                x.sub("out", y);
                break;
            case MUL:
                x.mul("out", y);
                break;
            case DIV:
                x.div("out", y);
                break;
            case SQRT:
                sd.math().sqrt("out", x);
                break;
            case NEG:
                sd.math().neg("out", x);
                break;
            case SUM:
                x.sum("out", 0);
                break;
            case MAX:
                x.max("out", 0);
                break;
            case MIN:
                x.min("out", 0);
                break;
            default:
                throw new IllegalArgumentException("unhandled op " + op);
        }
        sd.setOutputs("out");
        return sd;
    }

    /**
     * DOUBLE on the MLX lane against native over the host self-check corpus -- specials (signed zeros, subnormals,
     * the extremes, infinities, NaN, values at the edge of binary64's integer range, rounding ties) and the
     * pseudo-random patterns of every kind. On a device with f64 the lane computes in float64; on one without
     * (Metal) it is the exact soft binary64 of {@code FP64_SOFT_EXACT} -- the same assertion, bit for bit, holds for
     * both.
     */
    @ParameterizedTest(name = "{0}")
    @EnumSource(ValueOp.class)
    void mlxDoubleRowsMatchNativeBitForBit(ValueOp op) {
        assumeTrue(mlxLaneAvailable(), MLX_ABSENT);
        double[] x = op == ValueOp.SUM ? DOUBLE_SUM_CORPUS : hostParityCorpus("values");
        Map<String, INDArray> inputs = new LinkedHashMap<>();
        inputs.put("x", Nd4j.createFromArray(x));
        if (binary(op)) inputs.put("y", Nd4j.createFromArray(rotated(x, 7)));
        List<String> failures = new ArrayList<>();
        checkRow("DOUBLE " + op, () -> valueGraph(op, DataType.DOUBLE, x.length), inputs, new String[] {"out"}, false,
                failures);
        assertNoFailures("DOUBLE rows on " + MLX, failures);
    }

    /**
     * MUL and DIV over the host corpus's edge values alone, the pairs the rotation makes: a subnormal times a
     * subnormal (or a first-binade value by a half) rounds a subnormal result with gradual underflow, an odd
     * significand against the tie bases rounds exactly on binary64's halfway line, and the tiny-over-huge divisions
     * underflow the same way native's division does.
     */
    @ParameterizedTest(name = "{0}")
    @EnumSource(value = ValueOp.class, names = {"MUL", "DIV"})
    void mlxDoubleMulDivSubnormalResultAndTieRowsMatchNative(ValueOp op) {
        assumeTrue(mlxLaneAvailable(), MLX_ABSENT);
        double[] specials = hostParityCorpus("specials");
        List<String> failures = new ArrayList<>();
        for (int offset : new int[] {1, 5}) {
            Map<String, INDArray> inputs = new LinkedHashMap<>();
            inputs.put("x", Nd4j.createFromArray(specials));
            inputs.put("y", Nd4j.createFromArray(rotated(specials, offset)));
            checkRow("DOUBLE " + op + " specials/" + offset, () -> valueGraph(op, DataType.DOUBLE, specials.length),
                    inputs, new String[] {"out"}, false, failures);
        }
        assertNoFailures("DOUBLE " + op + " subnormal-result and tie rows on " + MLX, failures);
    }

    /**
     * INT64 on the MLX lane against native over values across the 32-bit and 53-bit boundaries and
     * the extremes: addition, subtraction and multiplication wrap exactly as native's 64-bit
     * arithmetic does, and the sum and the extrema stay exact beyond binary64's integer range.
     */
    @ParameterizedTest(name = "{0}")
    @EnumSource(value = ValueOp.class, names = {"ADD", "SUB", "MUL", "NEG", "SUM", "MAX", "MIN"})
    void mlxInt64RowsMatchNativeBitForBit(ValueOp op) {
        assumeTrue(mlxLaneAvailable(), MLX_ABSENT);
        Map<String, INDArray> inputs = new LinkedHashMap<>();
        inputs.put("x", Nd4j.createFromArray(LONG_CORPUS));
        if (binary(op)) inputs.put("y", Nd4j.createFromArray(rotated(LONG_CORPUS, 3)));
        List<String> failures = new ArrayList<>();
        checkRow("INT64 " + op, () -> valueGraph(op, DataType.INT64, LONG_CORPUS.length), inputs, new String[] {"out"},
                false, failures);
        assertNoFailures("INT64 rows on " + MLX, failures);
    }

    // ── FP8 / HALF / BFLOAT16 storage rows ───────────────────────────────────────────────────────────

    private enum Fp8Format {
        E4M3(DataType.FLOAT8),
        E5M2(DataType.FLOAT8_E5M2);

        final DataType type;

        Fp8Format(DataType type) {
            this.type = type;
        }
    }

    /** Hand-derived E4M3FN sources: both zeros, subnormal grid ends, max finite, saturation, an infinity, NaN, ties. */
    private static final double[] E4M3_NARROW_SOURCES = {
            0.0, -0.0, 0.001953125, -0.001953125, 0.013671875, -0.013671875, 0.015625, 448.0, -448.0, 416.0, 500.0, -500.0,
            1.0e30, -1.0e30, Double.POSITIVE_INFINITY, Double.NEGATIVE_INFINITY, Double.NaN, 1.0625, 1.1875,
            0.0009765625, 1.0, -1.0, 2.0, -2.0};

    /** Hand-derived E5M2 sources: both zeros, subnormal grid ends, max finite, the overflow threshold, infinity, NaN, ties. */
    private static final double[] E5M2_NARROW_SOURCES = {
            0.0, -0.0, 0.0000152587890625, -0.0000152587890625, 0.0000457763671875, -0.0000457763671875,
            0.00006103515625, 57344.0, -57344.0, 59000.0, -59000.0, 61440.0, -61440.0, 1.0e9, -1.0e9,
            Double.POSITIVE_INFINITY, Double.NEGATIVE_INFINITY, Double.NaN, 1.125, 1.375, 0.00000762939453125, 1.0, -1.0,
            2.0, -2.0};

    private static int[] allBytes() {
        int[] codes = new int[256];
        for (int i = 0; i < 256; i++) codes[i] = i;
        return codes;
    }

    private static int[] rotated(int[] values, int by) {
        int[] out = new int[values.length];
        for (int i = 0; i < values.length; i++) out[i] = values[(i + by) % values.length];
        return out;
    }

    /** An array of {@code type} holding exactly the raw storage bits named, never produced through a conversion. */
    private static INDArray fromBits(int[] bits, DataType type) {
        DataType carrier = type == DataType.HALF || type == DataType.BFLOAT16 ? DataType.UINT16 : DataType.UINT8;
        INDArray asInteger = Nd4j.createFromArray(bits).castTo(carrier);
        INDArray out = Nd4j.create(type, bits.length);
        Nd4j.exec(new BitCast(asInteger, type, out));
        return out;
    }

    /** {@code x -> identity -> cast -> identity}: the cast's input is an in-segment value, as in the other lane tests. */
    private static SameDiff castGraph(DataType from, DataType to, long length) {
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", from, length);
        SDVariable padded = sd.identity("padded", x);
        SDVariable cast = padded.castTo("cast", to);
        sd.identity("out", cast);
        sd.setOutputs("out");
        return sd;
    }

    /**
     * FP8 storage on the MLX lane (which has no FP8 dtype: a value is its UINT8 code,
     * {@code FP8_WIDEN_NARROW}) against native. WIDEN: all 256 codes of each format to FLOAT, HALF
     * and BFLOAT16. NARROW: the format's special-value sources, plus pseudo-random values, from
     * FLOAT, HALF and BFLOAT16, rounded with native's rounding and saturation. The sources are built from
     * raw bytes with {@link BitCast}, never through a conversion, so a widen defect cannot hide
     * behind a narrow one. DOUBLE to and from FP8 is a separate primitive the report names.
     */
    @ParameterizedTest(name = "{0}")
    @EnumSource(Fp8Format.class)
    void mlxFp8ConversionsMatchNativeBitForBit(Fp8Format format) {
        assumeTrue(mlxLaneAvailable(), MLX_ABSENT);
        List<String> failures = new ArrayList<>();
        DataType[] narrowTypes = {DataType.FLOAT, DataType.HALF, DataType.BFLOAT16};

        Map<String, INDArray> widenInputs = new LinkedHashMap<>();
        widenInputs.put("x", fromBits(allBytes(), format.type));
        for (DataType target : narrowTypes) {
            final DataType to = target;
            checkRow(format + " widen to " + to, () -> castGraph(format.type, to, 256), widenInputs,
                    new String[] {"out"}, false, failures);
        }

        double[] special = format == Fp8Format.E4M3 ? E4M3_NARROW_SOURCES : E5M2_NARROW_SOURCES;
        Nd4j.getRandom().setSeed(8100 + format.ordinal());
        INDArray random = Nd4j.rand(DataType.DOUBLE, 232).subi(0.5).muli(format == Fp8Format.E4M3 ? 1000.0 : 120000.0);
        INDArray sources = Nd4j.concat(0, Nd4j.createFromArray(special), random);
        for (DataType source : narrowTypes) {
            final DataType from = source;
            Map<String, INDArray> narrowInputs = new LinkedHashMap<>();
            narrowInputs.put("x", sources.castTo(from));
            checkRow(format + " narrow from " + from, () -> castGraph(from, format.type, sources.length()), narrowInputs,
                    new String[] {"out"}, false, failures);
        }
        assertNoFailures("FP8 conversions on " + MLX, failures);
    }

    private enum ArithmeticOp {
        ADD, SUB, MUL, DIV
    }

    private static SameDiff binaryGraph(ArithmeticOp op, DataType type, long length) {
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", type, length);
        SDVariable y = sd.placeHolder("y", type, length);
        switch (op) {
            case ADD:
                x.add("out", y);
                break;
            case SUB:
                x.sub("out", y);
                break;
            case MUL:
                x.mul("out", y);
                break;
            case DIV:
                x.div("out", y);
                break;
            default:
                throw new IllegalArgumentException("unhandled op " + op);
        }
        sd.setOutputs("out");
        return sd;
    }

    /**
     * FP8 arithmetic on the MLX lane against native over every pair of the rotation of all 256 codes
     * (NaN and infinity codes included): the operands widen to FLOAT32, the operation computes in
     * FLOAT32 and the result narrows back to an FP8 code with native's rounding, so the result code
     * is the one native produces for every pair.
     */
    @ParameterizedTest(name = "{0}")
    @EnumSource(ArithmeticOp.class)
    void mlxFp8ArithmeticMatchesNativeBitForBit(ArithmeticOp op) {
        assumeTrue(mlxLaneAvailable(), MLX_ABSENT);
        List<String> failures = new ArrayList<>();
        for (Fp8Format format : Fp8Format.values()) {
            final DataType type = format.type;
            Map<String, INDArray> inputs = new LinkedHashMap<>();
            inputs.put("x", fromBits(allBytes(), type));
            inputs.put("y", fromBits(rotated(allBytes(), 37), type));
            checkRow(format + " " + op, () -> binaryGraph(op, type, 256), inputs, new String[] {"out"}, false, failures);
        }
        assertNoFailures("FP8 arithmetic on " + MLX, failures);
    }

    /**
     * The finite 16-bit patterns of {@code type} (HALF: 5 exponent bits; BFLOAT16: 8): every 13th
     * pattern plus the extremes and the subnormal edges, so the rows span every exponent and the
     * rounding of both formats. No infinity or NaN: an operation over them has a payload that is
     * the hardware's choice, not a value; the rows prove the storage rounding.
     */
    private static int[] finitePatterns(DataType type, boolean withZero) {
        boolean half = type == DataType.HALF;
        int exponentShift = half ? 10 : 7;
        int exponentMask = half ? 0x1F : 0xFF;
        int[] specials = half
                ? new int[] {0x0000, 0x8000, 0x0001, 0x8001, 0x03FF, 0x0400, 0x7BFF, 0xFBFF, 0x3C00, 0xBC00}
                : new int[] {0x0000, 0x8000, 0x0001, 0x8001, 0x007F, 0x0080, 0x7F7F, 0xFF7F, 0x3F80, 0xBF80};
        TreeSet<Integer> patterns = new TreeSet<>();
        for (int p = 0; p <= 0xFFFF; p++) {
            if (p % 13 == 0) patterns.add(p);
        }
        for (int special : specials) patterns.add(special);
        List<Integer> kept = new ArrayList<>();
        for (int p : patterns) {
            if (((p >> exponentShift) & exponentMask) == exponentMask) continue;
            if (!withZero && (p & 0x7FFF) == 0) continue;
            kept.add(p);
        }
        int[] out = new int[kept.size()];
        for (int i = 0; i < out.length; i++) out[i] = kept.get(i);
        return out;
    }

    /**
     * HALF and BFLOAT16 storage on the MLX lane against native: each operation computes in FLOAT32
     * and rounds back to the 16-bit format with native's rounding (addition, subtraction,
     * multiplication and division over every exponent, overflow to infinity and the subnormal
     * range included), result bits compared exactly.
     */
    @ParameterizedTest(name = "{0}")
    @EnumSource(ArithmeticOp.class)
    void mlxHalfAndBfloat16StorageRowsMatchNativeBitForBit(ArithmeticOp op) {
        assumeTrue(mlxLaneAvailable(), MLX_ABSENT);
        List<String> failures = new ArrayList<>();
        for (DataType type : new DataType[] {DataType.HALF, DataType.BFLOAT16}) {
            final DataType rowType = type;
            int[] x = finitePatterns(rowType, op != ArithmeticOp.DIV);
            Map<String, INDArray> inputs = new LinkedHashMap<>();
            inputs.put("x", fromBits(x, rowType));
            inputs.put("y", fromBits(rotated(x, 1237), rowType));
            checkRow(rowType + " " + op, () -> binaryGraph(op, rowType, x.length), inputs, new String[] {"out"}, false,
                    failures);
        }
        assertNoFailures("HALF / BFLOAT16 rows on " + MLX, failures);
    }

    // ── float extrema rows ───────────────────────────────────────────────────────────────────────────

    private enum ExtremaOp {
        MAX, MIN, ARGMAX, ARGMIN
    }

    private static final double NAN = Double.NaN;
    private static final double INF = Double.POSITIVE_INFINITY;

    /**
     * Rows with ties at the extreme, NaN at the first, a middle and the last position, an all-NaN
     * row, infinite ties and an all-negative row: native's rule is the first NaN wins, otherwise
     * the strict extreme at the lowest position.
     */
    private static final double[][] EXTREMA_ROWS = {
            {1, 3, 3, -2, 0.5, 3, -7, 2},
            {NAN, 1, 2, NAN, -INF, INF, 0, 5},
            {1, 2, NAN, 4, NAN, -3, 0, 9},
            {1, 2, 3, 4, 5, 6, 7, NAN},
            {NAN, NAN, NAN, NAN, NAN, NAN, NAN, NAN},
            {-INF, -INF, 3, INF, INF, -5, 2, INF},
            {-3, -2, -1, -5, -4, -9, -7, -8}};

    /** Signed-zero ties: +0 and -0 compare equal, so the position is the lowest one whatever the sign. */
    private static final double[][] ZERO_TIE_ROWS = {
            {-0.0, 0.0, -0.0, 0.0, -1.0, -0.0, 0.0, -3.0},
            {0.0, -0.0, 0.0, -0.0, 1.0, 0.0, -0.0, 3.0},
            {-0.0, -0.0, 0.0, 0.0, -0.0, 0.0, -0.0, 0.0}};

    /** Subnormals of the storage type: a device that flushes them in float comparisons orders them as zero. */
    private static double[] subnormalRow(DataType type) {
        if (type == DataType.DOUBLE) {
            return new double[] {1.0e-310, 2.0e-310, 0.0, 1.5e-310, -1.0e-310, 5.0e-311, 2.0e-310, 3.0e-320};
        }
        return new double[] {1.0e-40, 2.0e-40, 0.0, 1.5e-40, -1.0e-40, 5.0e-41, 2.0e-40, 3.0e-45};
    }

    private static double[][] extremaRows(ExtremaOp op, DataType type) {
        List<double[]> rows = new ArrayList<>(Arrays.asList(EXTREMA_ROWS));
        rows.add(subnormalRow(type));
        if (op == ExtremaOp.ARGMAX || op == ExtremaOp.ARGMIN) rows.addAll(Arrays.asList(ZERO_TIE_ROWS));
        return rows.toArray(new double[0][]);
    }

    private static SameDiff extremaGraph(ExtremaOp op, DataType type, long rows) {
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", type, rows, 8);
        switch (op) {
            case MAX:
                x.max("out", 1);
                break;
            case MIN:
                x.min("out", 1);
                break;
            case ARGMAX:
                x.argmax("out", 1);
                break;
            case ARGMIN:
                x.argmin("out", 1);
                break;
            default:
                throw new IllegalArgumentException("unhandled op " + op);
        }
        sd.setOutputs("out");
        return sd;
    }

    private void checkExtrema(ExtremaOp op, boolean inLaneOnly) {
        List<String> failures = new ArrayList<>();
        for (DataType type : new DataType[] {DataType.FLOAT, DataType.DOUBLE}) {
            final DataType rowType = type;
            double[][] rows = extremaRows(op, rowType);
            Map<String, INDArray> inputs = new LinkedHashMap<>();
            inputs.put("x", Nd4j.createFromArray(rows).castTo(rowType));
            checkRow(op + " over " + rowType, () -> extremaGraph(op, rowType, rows.length), inputs,
                    new String[] {"out"}, inLaneOnly, failures);
        }
        assertNoFailures(op + " rows on " + MLX, failures);
    }

    /**
     * Float MAX / MIN / ARGMAX / ARGMIN on the MLX lane against native, FLOAT and DOUBLE: the NaN
     * rule (the first NaN wins with its exact bits), the lowest position on a tie, signed-zero
     * ties, infinities and a row of subnormals. On Metal the fold decides these comparisons on the
     * monotone integer key; elsewhere on the library's own compare -- one rule, one result.
     */
    @ParameterizedTest(name = "{0}")
    @EnumSource(ExtremaOp.class)
    void mlxFloatExtremaRowsMatchNativeBitForBit(ExtremaOp op) {
        assumeTrue(mlxLaneAvailable(), MLX_ABSENT);
        checkExtrema(op, false);
    }

    /**
     * The Metal-only rows: the same extrema, with the segment required to be compiled in the lane
     * with no native supplier. On Metal the subnormal row is the one a flushing float compare gets
     * wrong, so a pass proves the fold decided on the order key (and, for DOUBLE, on the key of the
     * soft pattern). Other hosts execute no such fold, so the row skips there with that reason; the
     * key's arithmetic is held to native on every host by the self-check and the Metal profile's
     * admission of these folds by the census.
     */
    @ParameterizedTest(name = "{0}")
    @EnumSource(ExtremaOp.class)
    void mlxMetalFloatExtremaAreFoldedInTheLaneOnTheOrderKey(ExtremaOp op) {
        assumeTrue(mlxLaneAvailable(), MLX_ABSENT);
        assumeTrue(appleSilicon(), "not running on Apple Silicon (os=" + System.getProperty("os.name", "") + ", arch="
                + System.getProperty("os.arch", "") + "): MLX's device here compares floats in IEEE, so the order-key "
                + "fold does not execute; the key's arithmetic is held to native by the catalog self-check and the "
                + "Metal profile's admission of these folds by the coverage census");
        checkExtrema(op, true);
    }
}
