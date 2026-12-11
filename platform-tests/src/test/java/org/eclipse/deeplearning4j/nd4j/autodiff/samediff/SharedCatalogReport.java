/*
 * Copyright (c) Eclipse Deeplearning4j
 * SPDX-License-Identifier: Apache-2.0
 */
package org.eclipse.deeplearning4j.nd4j.autodiff.samediff;

import java.io.File;
import java.io.IOException;
import java.io.InputStream;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.nio.file.StandardCopyOption;
import java.security.DigestInputStream;
import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collection;
import java.util.Collections;
import java.util.EnumSet;
import java.util.LinkedHashMap;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.TreeSet;
import java.util.function.Supplier;
import java.util.stream.Collectors;
import java.util.regex.Matcher;
import java.util.regex.Pattern;
import java.util.zip.ZipEntry;
import java.util.zip.ZipInputStream;
import org.bytedeco.javacpp.Loader;
import org.bytedeco.javacpp.Pointer;
import org.nd4j.common.config.ND4JSystemProperties;
import org.nd4j.linalg.api.ops.contract.KernelSpecContract;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.serde.json.JsonMappers;
import org.nd4j.shade.jackson.databind.JsonNode;

/**
 * Static pieces of the KernelSpec catalog report, addressed by name, for callers that read nothing else (ADR-0202
 * Decision 6). {@link #catalogSectionReport(String)} answers one of {@link #FULL} (the whole
 * {@code kernelSpecCatalogReport()}, for a caller that scans every section), {@link #CONSISTENCY}, {@link #COVERAGE},
 * {@link #RUNTIME_AGREEMENT}, {@link #CENSUS}, {@link #INVENTORY} or {@link #EXPORT} (the coverage export document the
 * whole report writes to a file); the writer renders only the ones a batch's consumers name.
 *
 * <p>Without {@link ND4JSystemProperties#KERNELSPEC_SHARED_REPORT_FILE} the named section is rendered in this JVM, as
 * the caller did before: a catalog section through {@link KernelSpecContract#catalogSectionReport(String)}, the census
 * through {@code kernelSpecLaneCoverageCensusReport("", "")}, the inventory through
 * {@code kernelSpecCatalogInventoryReport()}. With it, every section comes from the file one fresh JVM of the batch
 * wrote ({@link SharedCatalogReportWriterTest}), read once per JVM after checking that this JVM runs the same artifact
 * by content: the same jars and the native libraries they carry ({@link #fingerprint()}). A difference fails loudly,
 * naming the differing entries, and so does a name the file does not carry. No section is ever rendered locally while the property is set.
 *
 * <p>Who may read it. The text of every section here is a function of the artifact and of the dispatch state the
 * coverage sweep keys its cells on ({@code KernelLaneCoverage.cpp}'s {@code coverageSweepFingerprint}: the device
 * profiles and ADR-0168's dispatch epoch -- routing rules, numerics permissions, the helper switches including
 * {@code allowHelpers}, Triton's compile scope) and of what the catalog reads of the process BLAS
 * ({@link #hostBlasState()}). The writer JVM renders under the batch's defaults. So a caller may
 * read it only when it reads under those defaults (before it changes routing, helpers, device profiles or numerics, or
 * after restoring them), and only lines that are not per-JVM runtime evidence: the coverage section also carries
 * {@code COVERAGE_OBSERVED} / {@code COVERAGE_EVIDENCE} lines, which hold the writer JVM's evidence, never the
 * reader's. The first condition is checked on every read: the writer records its {@link #dispatchState()} (the
 * sweep's key, every dispatch input's value hash and the host BLAS facts), and a read in a JVM whose current state
 * differs throws, naming the differing inputs. It is never re-rendered.
 *
 * <p>File layout: {@link #HEADER}; {@code #sections <name>,...} naming the carried sections in order; one
 * {@code #fp <line>} per fingerprint input; {@code # end-fingerprint}; {@code #dispatch <length>} followed by exactly
 * {@code <length>} characters of the writer's {@link #dispatchState()}; then per section {@code #section <name>
 * <length>} followed by exactly {@code <length>} characters of section text.
 */
public final class SharedCatalogReport {
    /** {@code kernelSpecCatalogReport()}: every catalog section in report order, for a caller that scans all of them
     *  (a wording that any lane admission or probe can carry). */
    public static final String FULL = "full";
    /** {@code kernelSpecCatalogSectionReport("consistency")}: the catalog cross-check's own text (issues by kind). */
    public static final String CONSISTENCY = "consistency";
    /** {@code kernelSpecCatalogSectionReport("coverage")}: COVERAGE, COVERAGE_PROFILE, COVERAGE_EXPECTED,
     *  COVERAGE_NATIVE(_LANE), COVERAGE_BUILD*, COVERAGE_DELEGATION_EAGER_DTYPE, ... ({@code formatKernelLaneCoverageReport}). */
    public static final String COVERAGE = "coverage";
    /** {@code kernelSpecCatalogSectionReport("reference")}: the reference lane's verdict per row sample, every sample
     *  executed on the active backend (formatKernelReferenceLaneReport). */
    public static final String REFERENCE = "reference";
    /** {@code kernelSpecLaneCoverageCensusReport("", "")}: the census JSON document of every registered lane and row. */
    public static final String CENSUS = "census";
    /** {@code kernelSpecCatalogInventoryReport()}: the registry index, CONTRACT_ROW lines, numerics facts, lane tables. */
    public static final String INVENTORY = "inventory";
    /** {@code kernelSpecCatalogReport(exportPath)}'s export document: the JSON the coverage section writes to
     *  {@code exportPath} ({@code formatKernelLaneCoverageReport}: schemaVersion, identities, cells, rowCells, summaries,
     *  decodeCritical, observations, centralProgramEvidence). Not the census document ({@link #CENSUS}). */
    public static final String EXPORT = "export";
    /** {@code kernelSpecRuntimeAgreementReport("")}: every registered lane's COVERAGE_LANE_TOTALS,
     *  COVERAGE_RUNTIME_AGREEMENT and COVERAGE_RUNTIME_DISAGREEMENT lines, byte-identical to the coverage section's.
     *  The TOTALS line's witnessed column is the writer process's evidence, never the reader's. */
    public static final String RUNTIME_AGREEMENT = "runtime_agreement";

    /**
     * A shareable section and the one entry point that renders it alone, in the order the writer renders them: the
     * whole report first when it is named (it runs every sweep, so every later section reads warm cells), then the
     * export, the same whole report rendered again with an export path (warm), then the catalog report's own order
     * (consistency before coverage), then the runtime agreement, the coverage section's own identity cells, then the
     * census, whose cells the coverage sweep has already put in the native cell cache, then the inventory.
     */
    private enum Section {
        FULL_REPORT(FULL, null),
        EXPORT_DOCUMENT(EXPORT, null),
        CONSISTENCY_SECTION(CONSISTENCY, null),
        // A failure of the coverage render itself is one "COVERAGE_ERROR <what>" line in the section's place
        // (NativeOps_dsp_shared.cpp's catalogSections()/appendCatalogSection), not the section API's error line.
        COVERAGE_SECTION(COVERAGE, "COVERAGE_ERROR "),
        // As the coverage section: a failure of the reference render is one "REFERENCE_ERROR <what>" line in its place.
        REFERENCE_SECTION(REFERENCE, "REFERENCE_ERROR "),
        RUNTIME_AGREEMENT_SECTION(RUNTIME_AGREEMENT, "COVERAGE_RUNTIME_AGREEMENT_ERROR"),
        CENSUS_SECTION(CENSUS, null),
        INVENTORY_SECTION(INVENTORY, "CATALOG_INVENTORY_ERROR");

        final String sectionName;
        private final String errorPrefix;

        Section(String sectionName, String errorPrefix) {
            this.sectionName = sectionName;
            this.errorPrefix = errorPrefix;
        }

        static Section named(String name) {
            final String trimmed = name == null ? "" : name.trim();
            for (Section section : values())
                if (section.sectionName.equals(trimmed)) return section;
            throw new IllegalArgumentException("'" + trimmed + "' is not a shareable catalog section ("
                    + Arrays.stream(values()).map(s -> s.sectionName).collect(Collectors.joining(",")) + ")");
        }

        /** The section's text, rendered in this JVM. A native failure throws, so it is never returned or written as
         *  section content. */
        String render() {
            final String text;
            switch (this) {
                case FULL_REPORT:
                    text = checkedFullReport(Nd4j.getNativeOps().kernelSpecCatalogReport());
                    break;
                case EXPORT_DOCUMENT:
                    text = renderedExport();
                    break;
                case RUNTIME_AGREEMENT_SECTION:
                    // Every registered lane; throws on COVERAGE_RUNTIME_AGREEMENT_ERROR; cached per sweep state.
                    text = KernelSpecContract.runtimeAgreementReport();
                    break;
                case INVENTORY_SECTION:
                    text = Nd4j.getNativeOps().kernelSpecCatalogInventoryReport();
                    break;
                case CENSUS_SECTION:
                    text = checkedCensus(Nd4j.getNativeOps().kernelSpecLaneCoverageCensusReport("", ""));
                    break;
                default:
                    // Throws on KERNELSPEC_CATALOG_SECTION_ERROR; cached per section in this JVM.
                    text = KernelSpecContract.catalogSectionReport(sectionName);
                    break;
            }
            if (text == null || text.isEmpty())
                throw new IllegalStateException("the catalog report's " + sectionName + " section rendered nothing");
            if (errorPrefix != null && text.startsWith(errorPrefix))
                throw new IllegalStateException("the catalog report's " + sectionName + " section failed: " + text.trim());
            return text;
        }
    }

    /** The first line of a shared report. */
    static final String HEADER = "# dl4j-shared-catalog-report 3";
    private static final String SECTIONS_LINE = "#sections ";
    private static final String FINGERPRINT_LINE = "#fp ";
    private static final String END = "# end-fingerprint";
    private static final String DISPATCH_LINE = "#dispatch ";
    private static final String SECTION_LINE = "#section ";
    /** kernelSpecCoverageFingerprint()'s one line when native could not compute it (NativeOps_dsp_shared.cpp). */
    private static final String COVERAGE_FINGERPRINT_ERROR = "KERNELSPEC_COVERAGE_FINGERPRINT_ERROR";
    /** The line of kernelSpecCoverageFingerprint() that lists every dispatch input's value hash, ';'-separated. */
    private static final String INPUTS_LINE = "inputs=";
    /** The dispatch-state line of what the catalog reads of the host BLAS ({@link #hostBlasState()}). */
    private static final String HOST_BLAS_LINE = "hostBlas ";
    /** The GEMM entry points BlasHelper::hasGEMM reads for FLOAT32 and DOUBLE: initializeFunctions' slots 2 and 3
     *  (BlasHelper.cpp kBlasFunctionSymbols), as CpuNDArrayFactory's javaCppNativeFunctions resolves them. */
    private static final String[] HOST_GEMM_SYMBOLS = {"cblas_sgemm", "cblas_dgemm"};
    // A project jar (kernelspec_gate.sh's PROJECT): fingerprinted by content, with the libraries JavaCPP extracted.
    private static final String PROJECT_PATH = "/org/eclipse/deeplearning4j/";
    private static final int MAX_LISTED_DIFFERENCES = 20;

    private static SharedFile shared;
    private static boolean censusInstalled;

    /** A verified shared file: the coverage-sweep state its writer rendered under, and its sections. */
    private static final class SharedFile {
        final String dispatch;
        final Map<String, String> sections;

        SharedFile(String dispatch, Map<String, String> sections) {
            this.dispatch = dispatch;
            this.sections = sections;
        }
    }

    private SharedCatalogReport() {
    }

    /**
     * The named section's text ({@link #FULL}, {@link #CONSISTENCY}, {@link #COVERAGE}, {@link #RUNTIME_AGREEMENT},
     * {@link #CENSUS}, {@link #INVENTORY} or {@link #EXPORT}): from
     * the batch's shared file when {@link ND4JSystemProperties#KERNELSPEC_SHARED_REPORT_FILE} is set, rendered in this
     * JVM otherwise.
     *
     * @throws IllegalArgumentException when {@code name} is not a shareable section
     * @throws IllegalStateException when the render fails, or the shared file is unreadable, was written against other
     *                               jars or native libraries, or does not carry the section
     */
    public static String catalogSectionReport(String name) {
        final Section section = Section.named(name);
        final String path = sharedReportFile();
        // The JVM that writes the file renders: its render is the batch's one render (writesSharedReport).
        if (path.isEmpty() || writesSharedReport()) return section.render();
        final SharedFile file;
        synchronized (SharedCatalogReport.class) {
            if (shared == null) shared = readVerified(Paths.get(path));
            file = shared;
        }
        // On every read, not only the first: a caller may change routing, helpers, numerics or device profiles between
        // two reads, and the file holds the writer's cells, never this state's.
        requireWriterDispatchState(path, file.dispatch);
        final String text = file.sections.get(section.sectionName);
        if (text == null) {
            throw new IllegalStateException("the shared catalog report " + path + " carries the sections "
                    + file.sections.keySet() + "; this caller reads the " + section.sectionName + " section, which it does not "
                    + "carry (run_test_batch.sh's SHARED_REPORT_CONSUMERS must list it for this class)");
        }
        return text;
    }

    /**
     * True when this JVM is a reader of a batch-shared catalog report that already carries every named section
     * (so a row-scoped caller can reuse the batch's already-rendered coverage instead of launching a fresh native
     * sweep). Never triggers a native render.
     */
    static boolean hasSharedSections(String... names) {
        final String path = sharedReportFile();
        if (path.isEmpty() || writesSharedReport()) return false;
        final SharedFile file;
        synchronized (SharedCatalogReport.class) {
            if (shared == null) shared = readVerified(Paths.get(path));
            file = shared;
        }
        for (String name : names) {
            if (!file.sections.containsKey(Section.named(name).sectionName)) return false;
        }
        return true;
    }

    /**
     * Makes {@link KernelSpecContract#allCoverageCells()}, {@code coverage()} and {@code admits()} read the batch's
     * shared census: with {@link ND4JSystemProperties#KERNELSPEC_SHARED_REPORT_FILE} set, installs the file's
     * {@link #CENSUS} section (verified like every section) as this JVM's whole census, once per JVM
     * ({@link KernelSpecContract#installCoverageCensus(String)}). Without it, does nothing: the census loads natively at
     * its first read, as before. Call it before the class's first whole-census read; one after that throws.
     */
    public static void useSharedCoverageCensus() {
        if (sharedReportFile().isEmpty() || writesSharedReport()) return;
        synchronized (SharedCatalogReport.class) {
            // The read compares this JVM's dispatch state with the writer's, on every call, an installed census's too.
            final String census = catalogSectionReport(CENSUS);
            if (censusInstalled) return;
            KernelSpecContract.installCoverageCensus(census);
            censusInstalled = true;
        }
    }

    /**
     * ADR-0202 Decision 6 witness at a {@link KernelSpecContract#laneCoverageCells} reader: this JVM answers from an
     * installed whole census exactly when the batch shares one ({@link #useSharedCoverageCensus} installed it; the
     * writer's JVM renders its own and installs none). Otherwise every lane read goes to native.
     *
     * @throws IllegalStateException when the class read before installing, or something else installed a census
     */
    public static void requireCensusInstalledExactlyWhenShared() {
        final boolean shared = !sharedReportFile().isEmpty() && !writesSharedReport();
        if (KernelSpecContract.wholeCensusInstalled() != shared)
            throw new IllegalStateException(shared
                    ? "the batch shares a census (" + sharedReportFile() + ") but this JVM installed none: call "
                            + "useSharedCoverageCensus before the class's first coverage read"
                    : "the batch shares no census, yet this JVM's coverage state answers from an installed one");
    }

    /**
     * ADR-0202 Decision 6 witness for a class that flips a coverage-sweep input around its cases (allowHelpers, a
     * lane's applyEnvironment). It applies {@code flip}. Then:
     * <ul>
     *   <li>when the coverage-sweep state changed, the changed state must answer from no installed census, so a lane
     *       read under the flip goes to native ({@link KernelSpecContract#scopedLaneCoverageCells});</li>
     *   <li>{@code mustChange} requires the flip to change the state at all;</li>
     *   <li>the restorer {@code flip} returned must bring back the state it started in.</li>
     * </ul>
     * An unchanged state answers the census installed under it, which describes it.
     */
    static void requireFlipReadsNative(String what, Supplier<Runnable> flip, boolean mustChange) {
        final String before = coverageFingerprint();
        final Runnable restore = flip.get();
        try {
            final boolean changed = !before.equals(coverageFingerprint());
            if (mustChange && !changed)
                throw new IllegalStateException(what + " changed no coverage-sweep input (kernelSpecCoverageFingerprint): "
                        + "a lane read under it would answer the census of the state it started in");
            if (changed && KernelSpecContract.wholeCensusInstalled())
                throw new IllegalStateException(what + " changed the coverage-sweep state, yet the changed state answers "
                        + "from an installed whole census instead of native");
        } finally {
            restore.run();
        }
        if (!before.equals(coverageFingerprint()))
            throw new IllegalStateException(what + "'s restorer did not restore the coverage-sweep state");
    }

    /**
     * Renders the named sections in this JVM, in {@link Section} order whatever order they are named in, and writes
     * them to {@code target} under this JVM's fingerprint and dispatch state, through a temporary file renamed into
     * place. The dispatch state is read before and after the sections and must not move while they render.
     *
     * @throws IllegalArgumentException when nothing, or a name that is not a shareable section, is named
     * @return every written section's text by name, in the order written: the writer's own renders, which its
     *         read-back through {@link #catalogSectionReport(String)} must equal
     */
    static Map<String, String> write(Path target, Collection<String> names) throws IOException {
        if (names.isEmpty())
            throw new IllegalArgumentException("name the catalog sections the shared report carries ("
                    + ND4JSystemProperties.KERNELSPEC_SHARED_REPORT_SECTIONS + ")");
        final Set<Section> selected = EnumSet.noneOf(Section.class);
        for (String name : names) selected.add(Section.named(name));
        final String dispatchBefore = dispatchState();
        final Map<String, String> sections = new LinkedHashMap<>();
        for (Section section : selected) sections.put(section.sectionName, section.render());
        final String dispatch = dispatchState();
        if (!dispatch.equals(dispatchBefore)) {
            throw new IllegalStateException("rendering the shared catalog sections changed the coverage sweep's dispatch "
                    + "state, so no one state describes them. Before only: "
                    + difference(dispatchItems(dispatchBefore), dispatchItems(dispatch)) + "; after only: "
                    + difference(dispatchItems(dispatch), dispatchItems(dispatchBefore)));
        }
        final StringBuilder text = new StringBuilder(HEADER).append('\n')
                .append(SECTIONS_LINE).append(String.join(",", sections.keySet())).append('\n');
        for (String line : fingerprint()) text.append(FINGERPRINT_LINE).append(line).append('\n');
        text.append(END).append('\n');
        text.append(DISPATCH_LINE).append(dispatch.length()).append('\n').append(dispatch);
        for (Map.Entry<String, String> section : sections.entrySet()) {
            text.append(SECTION_LINE).append(section.getKey()).append(' ').append(section.getValue().length())
                    .append('\n').append(section.getValue());
        }
        final Path directory = target.toAbsolutePath().getParent();
        Files.createDirectories(directory);
        final Path temp = Files.createTempFile(directory, target.getFileName().toString(), ".tmp");
        try {
            Files.write(temp, text.toString().getBytes(StandardCharsets.UTF_8));
            Files.move(temp, target, StandardCopyOption.ATOMIC_MOVE);
        } finally {
            Files.deleteIfExists(temp);
        }
        return Collections.unmodifiableMap(sections);
    }

    /**
     * The batch's one write, for whichever JVM writes it (SharedCatalogReportWriterTest's stage, or the gate's
     * KernelSpecCatalogConsistencyTest): {@link #write}, then the file read back through the readers' own verification
     * (fingerprint, dispatch state, length framing) with every section byte-identical to this JVM's render. When the
     * whole report is written, ScopedCoverageReportWitnessTest's two witnesses that need it rendered in their own
     * process run on it: {@code catalogSections} are the catalog sections rendered alone before it
     * (ScopedCoverageReportWitnessTest.renderCatalogSections), so each computed its own cells.
     *
     * @throws IllegalArgumentException when the whole report is named and {@code catalogSections} is null
     * @throws IllegalStateException    when {@code target} exists, or the file does not read back as written
     */
    static Map<String, String> writeWitnessed(Path target, Collection<String> names, List<String> catalogSections)
            throws IOException {
        if (Files.exists(target))
            throw new IllegalStateException(target + " exists: a batch writes its shared catalog report once");
        if (names.contains(FULL) && catalogSections == null)
            throw new IllegalArgumentException("the whole report is written, so the catalog sections must be rendered "
                    + "alone before it, for its slice witness");
        final Map<String, String> rendered = write(target, names);
        final SharedFile file = readVerified(target);
        requireWriterDispatchState(target.toString(), file.dispatch);
        if (!file.sections.keySet().equals(rendered.keySet()))
            throw new IllegalStateException(target + " reads back the sections " + file.sections.keySet()
                    + ", not the written " + rendered.keySet());
        for (Map.Entry<String, String> section : rendered.entrySet()) {
            final String read = file.sections.get(section.getKey());
            if (!section.getValue().equals(read))
                throw new IllegalStateException("the " + section.getKey() + " section read back from " + target
                        + " is not what this JVM rendered (" + section.getValue().length() + " chars rendered, "
                        + read.length() + " read)");
        }
        final String whole = rendered.get(FULL);
        if (whole != null) {
            ScopedCoverageReportWitnessTest.assertSectionsAreTheWholeReportsSlices(catalogSections, whole);
            ScopedCoverageReportWitnessTest.assertObservedCoverageIsTheReportsObservedLines(whole);
        }
        return rendered;
    }

    /** The sections this JVM is to write ({@link ND4JSystemProperties#KERNELSPEC_SHARED_REPORT_SECTIONS}): set only for
     *  the JVM run_test_batch.sh makes the batch's writer, empty in every other. */
    static List<String> sectionsToWrite() {
        final List<String> sections = new ArrayList<>();
        for (String name : System.getProperty(ND4JSystemProperties.KERNELSPEC_SHARED_REPORT_SECTIONS, "").split(",")) {
            final String trimmed = name.trim();
            if (!trimmed.isEmpty() && !trimmed.startsWith("${")) sections.add(trimmed);
        }
        return sections;
    }

    /** Whether this JVM writes the batch's file: it renders every section itself, and reads none from the file. */
    static boolean writesSharedReport() {
        return !sharedReportFile().isEmpty() && !sectionsToWrite().isEmpty();
    }

    /** The trimmed property, empty when unset or left as an unresolved Maven expression. */
    static String sharedReportFile() {
        final String value = System.getProperty(ND4JSystemProperties.KERNELSPEC_SHARED_REPORT_FILE, "").trim();
        return value.startsWith("${") ? "" : value;
    }

    /** The whole report's first line (formatKernelSpecCatalogReport, KernelSpecConsistency.cpp). */
    private static final String FULL_REPORT_HEADER = "KernelSpec catalog cross-check:";
    /** A catalog section's failure in the whole report: one {@code <NAME>_ERROR <what>} line in its place
     *  (NativeOps_dsp_shared.cpp's catalogSections() / appendCatalogSection), whatever the section. */
    private static final Pattern SECTION_ERROR_LINE = Pattern.compile("^[A-Z][A-Z0-9_]*_ERROR .*$", Pattern.MULTILINE);

    /** A whole report that does not open with the cross-check, or carries any section's failure line, throws: a
     *  failed section must never let a reader that scans every line pass for want of lines. */
    private static String checkedFullReport(String text) {
        if (text == null || !text.startsWith(FULL_REPORT_HEADER))
            throw new IllegalStateException("kernelSpecCatalogReport() does not open with '" + FULL_REPORT_HEADER + "': "
                    + (text == null ? "no report" : text.substring(0, Math.min(200, text.length()))));
        final Matcher error = SECTION_ERROR_LINE.matcher(text);
        if (error.find())
            throw new IllegalStateException("kernelSpecCatalogReport() carries a failed section: " + error.group());
        return text;
    }

    /** The export document's opening ({@code KernelLaneCoverage.cpp}'s {@code formatKernelLaneCoverageReport}). */
    private static final String EXPORT_DOCUMENT_OPENING = "{\"schemaVersion\":";

    /**
     * The whole report rendered with an export path of this JVM's own, its export document returned. The report's text
     * is checked like {@link #FULL}'s: a failed coverage render is a {@code COVERAGE_ERROR} line there, and the file
     * is then never complete, so a failure throws and is never returned or written as the export.
     */
    private static String renderedExport() {
        try {
            final Path file = Files.createTempFile("shared-catalog-export-", ".json");
            try {
                checkedFullReport(Nd4j.getNativeOps().kernelSpecCatalogReport(file.toString()));
                final String document = new String(Files.readAllBytes(file), StandardCharsets.UTF_8);
                if (!document.startsWith(EXPORT_DOCUMENT_OPENING) || !document.trim().endsWith("}"))
                    throw new IllegalStateException("kernelSpecCatalogReport(" + file + ") wrote no complete export "
                            + "document: " + document.substring(0, Math.min(200, document.length())));
                return document;
            } finally {
                Files.deleteIfExists(file);
            }
        } catch (IOException e) {
            throw new IllegalStateException("cannot hand the coverage export through a file of this JVM's", e);
        }
    }

    /** A census document whose {@code error} is set, or that has no {@code coverage} array, throws. */
    private static String checkedCensus(String json) {
        if (json == null || json.isEmpty())
            throw new IllegalStateException("kernelSpecLaneCoverageCensusReport returned no document");
        final JsonNode root;
        try {
            root = JsonMappers.getMapper().readTree(json);
        } catch (IOException e) {
            throw new IllegalStateException("the census document is not JSON", e);
        }
        final JsonNode error = root.get("error");
        if (error != null && !error.isNull())
            throw new IllegalStateException("the census failed: " + error.asText());
        final JsonNode coverage = root.get("coverage");
        if (coverage == null || !coverage.isArray())
            throw new IllegalStateException("the census document has no coverage array");
        return json;
    }

    private static SharedFile readVerified(Path path) {
        final String text;
        try {
            text = new String(Files.readAllBytes(path), StandardCharsets.UTF_8);
        } catch (IOException e) {
            throw new IllegalStateException("cannot read the shared catalog report " + path + " ("
                    + ND4JSystemProperties.KERNELSPEC_SHARED_REPORT_FILE + "); run_test_batch.sh writes it before the "
                    + "stages that read it", e);
        }
        int at = 0;
        int newline = lineEnd(text, at, path);
        if (!HEADER.equals(text.substring(at, newline)))
            throw new IllegalStateException(path + " is not a shared catalog report: its first line is not '" + HEADER
                    + "'");
        at = newline + 1;
        newline = lineEnd(text, at, path);
        final String sectionsLine = text.substring(at, newline);
        if (!sectionsLine.startsWith(SECTIONS_LINE))
            throw new IllegalStateException(path + ": the line after the header must be '" + SECTIONS_LINE
                    + "<name>,...', not '" + sectionsLine + "'");
        final List<String> declared = Arrays.asList(sectionsLine.substring(SECTIONS_LINE.length()).split(","));
        at = newline + 1;
        final List<String> recorded = new ArrayList<>();
        while (true) {
            newline = lineEnd(text, at, path);
            final String line = text.substring(at, newline);
            at = newline + 1;
            if (END.equals(line)) break;
            if (!line.startsWith(FINGERPRINT_LINE))
                throw new IllegalStateException(path + ": unexpected fingerprint line '" + line + "'");
            recorded.add(line.substring(FINGERPRINT_LINE.length()));
        }
        final List<String> current = fingerprint();
        if (!recorded.equals(current)) {
            throw new IllegalStateException("the shared catalog report " + path + " was written against other jars or "
                    + "native libraries than this JVM runs; it is refused. Only in the report: "
                    + difference(recorded, current) + "; only in this JVM: " + difference(current, recorded));
        }
        newline = lineEnd(text, at, path);
        final String dispatchLine = text.substring(at, newline);
        at = newline + 1;
        if (!dispatchLine.startsWith(DISPATCH_LINE))
            throw new IllegalStateException(path + ": the line after '" + END + "' must be '" + DISPATCH_LINE
                    + "<length>', not '" + dispatchLine + "'");
        final int dispatchLength;
        try {
            dispatchLength = Integer.parseInt(dispatchLine.substring(DISPATCH_LINE.length()).trim());
        } catch (NumberFormatException e) {
            throw new IllegalStateException(path + ": the dispatch state has no length: '" + dispatchLine + "'", e);
        }
        if (dispatchLength <= 0 || dispatchLength > text.length() - at)
            throw new IllegalStateException(path + ": the dispatch state is truncated (" + dispatchLength
                    + " characters declared, " + (text.length() - at) + " remain)");
        final String dispatch = text.substring(at, at + dispatchLength);
        at += dispatchLength;
        final Map<String, String> sections = new LinkedHashMap<>();
        while (at < text.length()) {
            newline = lineEnd(text, at, path);
            final String line = text.substring(at, newline);
            at = newline + 1;
            final String[] fields =
                    line.startsWith(SECTION_LINE) ? line.substring(SECTION_LINE.length()).split(" ") : new String[0];
            if (fields.length != 2)
                throw new IllegalStateException(path + ": expected '" + SECTION_LINE + "<name> <length>', found '"
                        + line + "'");
            final int length;
            try {
                length = Integer.parseInt(fields[1]);
            } catch (NumberFormatException e) {
                throw new IllegalStateException(path + ": section " + fields[0] + " has no length: '" + line + "'", e);
            }
            if (length < 0 || length > text.length() - at)
                throw new IllegalStateException(path + ": section " + fields[0] + " is truncated (" + length
                        + " characters declared, " + (text.length() - at) + " remain)");
            if (sections.put(fields[0], text.substring(at, at + length)) != null)
                throw new IllegalStateException(path + ": section " + fields[0] + " appears twice");
            at += length;
        }
        if (!new ArrayList<>(sections.keySet()).equals(declared))
            throw new IllegalStateException(path + " declares the sections " + declared + " but carries "
                    + sections.keySet());
        return new SharedFile(dispatch, Collections.unmodifiableMap(sections));
    }

    /**
     * This JVM's coverage-sweep key ({@code kernelSpecCoverageFingerprint()}, NativeOpsDsp.h): the registered row count,
     * every lane engine with its device profile keys and the dispatch-epoch hash, then every dispatch input's value hash
     * (routing rules, numerics permissions, helper switches, Triton's compile scope, the device-profile override). A
     * native failure throws.
     */
    static String coverageFingerprint() {
        final String text = Nd4j.getNativeOps().kernelSpecCoverageFingerprint();
        if (text == null || text.isEmpty() || text.startsWith(COVERAGE_FINGERPRINT_ERROR))
            throw new IllegalStateException("kernelSpecCoverageFingerprint() failed: "
                    + (text == null ? "no text" : text.trim()));
        return text;
    }

    /**
     * What the catalog reads of the process BLAS, by value, as one line. {@code NATIVE_CONTRACTION_ORDER}
     * (KernelSpecConsistency.cpp appendKernelSpecCatalogInventory) is VENDOR for FLOAT32 / DOUBLE exactly when
     * {@code hostBlasGemm} holds (ContractTemplates.cpp nativeContractionOrder): {@code env_isEnableBlas} and
     * {@code BlasHelper::hasGEMM} (RuntimeOracles.cpp liveHostBlasGemm), which is false under {@code SD_BLAS_FALLBACK}
     * (read once from the environment, CoreConfig.cpp) and otherwise asks whether the process resolves that GEMM
     * (BlasHelper.cpp initializeFunctions). Which BLAS build resolves it decides no line: the reference harness and the
     * conformance comparator run native under BlasHelper::ThreadDelegationOff, so no section executes a BLAS routine.
     * {@code enableBlas} can change at run time, so this is part of the state every read compares, not of the
     * once-per-JVM {@link #fingerprint()}.
     */
    static String hostBlasState() {
        final StringBuilder line = new StringBuilder(HOST_BLAS_LINE)
                .append("enableBlas=").append(Nd4j.getEnvironment().isEnableBlas() ? 1 : 0)
                .append(" blasFallback=").append(System.getenv("SD_BLAS_FALLBACK") != null ? 1 : 0);
        for (String symbol : HOST_GEMM_SYMBOLS) {
            final Pointer address = Loader.addressof(symbol);
            line.append(' ').append(symbol).append('=').append(address != null && !address.isNull() ? 1 : 0);
        }
        return line.toString();
    }

    /**
     * The state a read must share with the writer, one input per line: {@link #coverageFingerprint()}, then
     * {@link #hostBlasState()}. A native failure throws.
     */
    static String dispatchState() {
        final String coverage = coverageFingerprint();
        return coverage + (coverage.endsWith("\n") ? "" : "\n") + hostBlasState() + "\n";
    }

    /** Throws unless this JVM's {@link #dispatchState()} is the one the shared file's writer rendered under. */
    private static void requireWriterDispatchState(String path, String writer) {
        final String current = dispatchState();
        if (writer.equals(current)) return;
        final List<String> recorded = dispatchItems(writer);
        final List<String> here = dispatchItems(current);
        throw new IllegalStateException("the shared catalog report " + path + " was rendered under another coverage-sweep "
                + "dispatch state than this JVM reads under (routing rules, numerics permissions, helper switches such as "
                + "allowHelpers, Triton's compile scope, device profiles, the registered rows or the host BLAS GEMM facts); "
                + "it is refused and never "
                + "re-rendered. Only in the report: " + difference(recorded, here) + "; only in this JVM: "
                + difference(here, recorded));
    }

    /** A coverage fingerprint's lines, its inputs= line split into one item per input, for a mismatch message. */
    private static List<String> dispatchItems(String fingerprint) {
        final List<String> items = new ArrayList<>();
        for (String line : fingerprint.split("\n")) {
            if (line.isEmpty()) continue;
            if (!line.startsWith(INPUTS_LINE)) {
                items.add(line);
                continue;
            }
            for (String input : line.substring(INPUTS_LINE.length()).split(";"))
                if (!input.isEmpty()) items.add("inputs " + input);
        }
        return items;
    }

    private static int lineEnd(String text, int at, Path path) {
        final int newline = text.indexOf('\n', at);
        if (newline < 0)
            throw new IllegalStateException(path + " ends inside its header or a section line: an incomplete shared "
                    + "catalog report");
        return newline;
    }

    private static List<String> difference(List<String> from, List<String> other) {
        final Set<String> exclude = new LinkedHashSet<>(other);
        return from.stream().filter(line -> !exclude.contains(line)).limit(MAX_LISTED_DIFFERENCES)
                .collect(Collectors.toList());
    }

    /**
     * What decides the report in this JVM, by content, one sorted line per input: every jar of the test classpath (a
     * project jar by SHA-256 and size, any other by size and modification time, as kernelspec_gate.sh records the
     * classpath) and, read from each project jar itself, every native library it carries by that entry's SHA-256 and
     * size: libnd4j's own libraries and the vendor libraries the jar bundles for helpers and lanes. The jar's digest
     * already covers those bytes; the entry lines name the library that differs.
     *
     * <p>Never the files JavaCPP's cache resolves for this JVM: a library a preset preloads from a system path
     * (preloadpath) is a symbolic link in the cache, which any JVM sharing the cache may rewrite, so two JVMs of one
     * batch can resolve different third-party files (OpenBLAS, libgfortran, libquadmath, libgcc_s, a system
     * libtbbmalloc). None of those decides a line except through the host BLAS GEMM facts, which
     * {@link #hostBlasState()} records by value. Classpath directories (this module's own classes) are not inputs of
     * the native report.
     *
     * <p>What JavaCPP loaded from anywhere else is an input by its real file's content ({@code loaded} lines): a
     * system library, or a {@code -Dorg.bytedeco.javacpp.pathsFirst=true} sideload of a native build. So two opt-in
     * JVMs that sideload the same files agree, while a sideload of another build, or a reader whose
     * {@code javacpp pathsFirst} differs from the writer's, is refused. A library JavaCPP could load only by name
     * ({@code System.loadLibrary}) is a {@code loaded-by-name} line.
     */
    static List<String> fingerprint() {
        // The backend loads first: the libraries it loaded from outside the jars are inputs.
        Nd4j.getNativeOps();
        final String classPath = testClassPath();
        final List<String> lines = new ArrayList<>();
        for (String entry : classPath.split(File.pathSeparator)) {
            if (entry.isEmpty() || !entry.endsWith(".jar")) continue;
            final Path jar = Paths.get(entry);
            if (!Files.isRegularFile(jar)) continue;
            try {
                if (!entry.contains(PROJECT_PATH)) {
                    lines.add("ext " + Files.size(jar) + " " + Files.getLastModifiedTime(jar).toMillis() + " " + entry);
                    continue;
                }
                fingerprintProjectJar(jar, entry, lines);
            } catch (IOException e) {
                throw new IllegalStateException("cannot fingerprint the classpath entry " + entry, e);
            }
        }
        try {
            addLibrariesLoadedOutsideClasspathJars(lines);
        } catch (IOException e) {
            throw new IllegalStateException("cannot fingerprint the libraries JavaCPP loaded", e);
        }
        lines.add("javacpp pathsFirst=" + (javaCppPathsFirst() ? 1 : 0));
        Collections.sort(lines);
        return lines;
    }

    /** Surefire's forked JVM states the test classpath here; java.class.path may be its booter jar alone. */
    private static String testClassPath() {
        return System.getProperty("surefire.test.class.path", System.getProperty("java.class.path", ""));
    }

    /** JavaCPP's own reading of its pathsFirst switch (Loader's static initializer): "true", "t" or an EMPTY value. */
    private static boolean javaCppPathsFirst() {
        String value = System.getProperty(ND4JSystemProperties.JAVACPP_PATHS_FIRST_ALIAS, "false").toLowerCase();
        value = System.getProperty(ND4JSystemProperties.JAVACPP_PATHS_FIRST, value).toLowerCase();
        return value.equals("true") || value.equals("t") || value.isEmpty();
    }

    /**
     * Whether {@code real} lies in the directory JavaCPP extracts a classpath jar into ({@code <cache>/<jar file
     * name>/}): a file that jar's own fingerprint line covers. Anything else JavaCPP's cache holds (its
     * {@code lib64/} copies of system files) and every file outside the cache is not covered.
     */
    static boolean extractedFromClasspathJar(Path real) throws IOException {
        final Path cacheDir = Loader.getCacheDir().toPath().toRealPath();
        for (String entry : testClassPath().split(File.pathSeparator)) {
            if (!entry.endsWith(".jar")) continue;
            if (real.startsWith(cacheDir.resolve(Paths.get(entry).getFileName().toString()))) return true;
        }
        return false;
    }

    /** One {@code loaded} line per library JavaCPP loaded from outside every classpath jar's extraction, by content. */
    private static void addLibrariesLoadedOutsideClasspathJars(List<String> lines) throws IOException {
        final Set<String> loaded = new TreeSet<>();
        for (String filename : Loader.getLoadedLibraries().values()) {
            if (filename == null || filename.isEmpty()) continue;
            final Path file = Paths.get(filename);
            if (!file.isAbsolute() || !Files.exists(file)) {
                loaded.add("loaded-by-name " + filename);  // JavaCPP fell back on System.loadLibrary
                continue;
            }
            final Path real = file.toRealPath();
            if (extractedFromClasspathJar(real)) continue;
            loaded.add("loaded " + sha256(real) + " " + Files.size(real) + " " + real);
        }
        lines.addAll(loaded);
    }

    private static String sha256(Path file) throws IOException {
        final MessageDigest digest = sha256Digest();
        final byte[] buffer = new byte[1 << 20];
        try (InputStream in = Files.newInputStream(file)) {
            for (int read = in.read(buffer); read >= 0; read = in.read(buffer)) digest.update(buffer, 0, read);
        }
        return hex(digest.digest());
    }

    /**
     * A project jar's {@code jar} line and, from the same single read, one {@code native} line per native library entry
     * it carries, by the entry's own content. Every byte of the file passes through the jar's digest once: the zip
     * reader reads through it, and what follows the last entry (the central directory) is drained through it.
     */
    private static void fingerprintProjectJar(Path jar, String entry, List<String> lines) throws IOException {
        final MessageDigest whole = sha256Digest();
        final List<String> natives = new ArrayList<>();
        final byte[] buffer = new byte[1 << 20];
        try (InputStream file = Files.newInputStream(jar);
             DigestInputStream digested = new DigestInputStream(file, whole);
             ZipInputStream zip = new ZipInputStream(digested)) {
            for (ZipEntry member = zip.getNextEntry(); member != null; member = zip.getNextEntry()) {
                if (member.isDirectory() || !isNativeLibrary(member.getName())) continue;
                final MessageDigest content = sha256Digest();
                long size = 0;
                for (int read = zip.read(buffer); read >= 0; read = zip.read(buffer)) {
                    content.update(buffer, 0, read);
                    size += read;
                }
                natives.add("native " + hex(content.digest()) + " " + size + " " + jar.getFileName() + "!/"
                        + member.getName());
            }
            while (digested.read(buffer) >= 0) {
                // the central directory: part of the jar's digest
            }
        }
        lines.add("jar " + hex(whole.digest()) + " " + Files.size(jar) + " " + entry);
        lines.addAll(natives);
    }

    /** A jar entry JavaCPP extracts and loads as a native library: {@code .so}, a versioned {@code .so.N}, {@code .dylib}
     *  or {@code .dll}. */
    private static boolean isNativeLibrary(String name) {
        final String file = name.substring(name.lastIndexOf('/') + 1);
        return file.endsWith(".so") || file.contains(".so.") || file.endsWith(".dylib") || file.endsWith(".dll");
    }

    private static MessageDigest sha256Digest() {
        try {
            return MessageDigest.getInstance("SHA-256");
        } catch (NoSuchAlgorithmException e) {
            throw new IllegalStateException("SHA-256 is unavailable", e);
        }
    }

    private static String hex(byte[] digest) {
        final StringBuilder hex = new StringBuilder();
        for (byte b : digest) hex.append(String.format("%02x", b & 0xff));
        return hex.toString();
    }
}
