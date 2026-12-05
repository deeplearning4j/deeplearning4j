/*
 * Copyright (c) Eclipse Deeplearning4j
 * SPDX-License-Identifier: Apache-2.0
 */
package org.eclipse.deeplearning4j.nd4j.autodiff.samediff;

import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.TreeMap;
import java.util.regex.Matcher;
import java.util.regex.Pattern;
import java.util.stream.Collectors;
import java.util.stream.Stream;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.nd4j.common.tests.tags.TagNames;

import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * ADR-0202 Decision 6 tripwire: no platform-tests class reaches a whole-catalog native sweep except through
 * {@link SharedCatalogReport}. A cold whole sweep costs minutes on nd4j-native (k13i AFTER: the whole census 941 s, the
 * rest of the whole report 741 s, every lane's runtime agreement 445-700 s) and Surefire forks one JVM per class, so one
 * direct call costs a batch that much again for every class that makes it. A source scan, so it costs no native call
 * and fails at compile-and-test time, before the sweep runs.
 *
 * <p>What counts as whole: the native entries whose own documentation (NativeOpsDsp.h) says they walk every lane x row x
 * dtype cell, every lane's identity cells, or execute every row sample. Row-, lane- and section-scoped entries, the
 * inventory and the registration report are not. A file may make a whole call only under an allowance listed here with
 * its reason. A new whole native entry needs a pattern here too: the native cold-sweep counter (ADR-0202, next header
 * round) closes that gap at run time.
 *
 * <p>Second check: a class that reads a shared section is listed in run_test_batch.sh's SHARED_REPORT_CONSUMERS with
 * that section, or its fork never gets the file and renders the section itself.
 */
@Tag(TagNames.BACKEND_FREE)
class SharedCatalogReportBypassGuardTest {

    /** A whole-catalog native call and why it costs a whole sweep. */
    private enum WholeCall {
        CATALOG_REPORT("\\bkernelSpecCatalogReport\\s*\\(",
                "the whole report: every catalog section, the coverage sweep and the reference lane"),
        CATALOG_ISSUE_COUNT("\\bkernelSpecCatalogIssueCount\\s*\\(",
                "the catalog cross-check with its emission sweep (crossCheckKernelSpecCatalogEmissionSweep: every lane x "
                        + "row x dtype dry-run emission, OpenVINO compile_model included); "
                        + "kernelSpecCatalogRegistrationIssueCount/Report is the registration half alone"),
        COVERAGE_CENSUS("\\bkernelSpecCoverageCensusReport\\s*\\(", "the whole census: every lane x row x dtype cell"),
        ALL_COVERAGE_CELLS("\\bKernelSpecContract\\s*\\.\\s*allCoverageCells\\s*\\(",
                "the whole census, loaded natively unless the class installs the shared one first "
                        + "(SharedCatalogReport.useSharedCoverageCensus)"),
        LANE_CENSUS_EVERY_LANE("\\bkernelSpecLaneCoverageCensusReport\\s*\\(\\s*\"\"",
                "the lane census with no lane named: every lane x row x dtype cell"),
        RUNTIME_AGREEMENT_EVERY_LANE(
                "\\bkernelSpecRuntimeAgreementReport\\s*\\(\\s*\"\"|\\bKernelSpecContract\\s*\\.\\s*runtimeAgreementReport\\s*\\(\\s*\\)",
                "every lane's identity cells"),
        OPERAND_DTYPE_CENSUS("\\bkernelSpecOperandDtypeCensusReport\\s*\\(",
                "a dry-run emission per row x input position x dtype x lane"),
        DELEGATION_VALUE_SWEEP_EVERY_ROW("\\bkernelSpecDelegationValueSweepReport\\s*\\(\\s*\"\"",
                "every vendor helper of every helper row, executed"),
        PRIMITIVE_DECLARATION_REPORT("\\bkernelSpecPrimitiveDeclarationReport\\s*\\(",
                "every registered row's program derivation per census cell (KernelPrimitiveConformance.cpp "
                        + "program_table_closure_rowfacts: 2380 s in k12-d); a row filter does not make it scoped here, "
                        + "the budgeted form with no filter is the same whole build"),
        WHOLE_COST_SECTION(
                "\\b(?:KernelSpecContract\\s*\\.\\s*catalogSectionReport|kernelSpecCatalogSectionReport)\\s*\\(\\s*([^,)]*)",
                "a catalog section that costs a whole sweep (consistency: the cross-check with its emission sweep; "
                        + "coverage, reference, delegation_vocab, route_verdict_fallback) or a section the source does "
                        + "not name");

        final Pattern pattern;
        final String why;

        WholeCall(String regex, String why) {
            this.pattern = Pattern.compile(regex);
            this.why = why;
        }
    }

    /** Catalog sections whose render alone is a whole sweep (NativeOpsDsp.h kernelSpecCatalogSectionReport). */
    private static final Set<String> WHOLE_COST_SECTIONS = new LinkedHashSet<>(Arrays.asList(
            "\"consistency\"", "\"coverage\"", "\"reference\"", "\"delegation_vocab\"",
            "\"route_verdict_fallback\""));

    /** A file's allowance: how many calls of which kinds it may make, and why. */
    private static final class Allowance {
        final Map<WholeCall, Integer> calls;
        final String why;

        Allowance(Map<WholeCall, Integer> calls, String why) {
            this.calls = calls;
            this.why = why;
        }
    }

    private static final Map<String, Allowance> ALLOWANCES = new LinkedHashMap<>();

    static {
        Map<WholeCall, Integer> every = new LinkedHashMap<>();
        for (WholeCall call : WholeCall.values()) every.put(call, Integer.MAX_VALUE);
        ALLOWANCES.put("SharedCatalogReport.java", new Allowance(every,
                "the renderer: each shared section's one entry point, rendered once per batch by the batch's writer "
                        + "(the writer stage, or the gate's KernelSpecCatalogConsistencyTest)"));
        ALLOWANCES.put("ScopedCoverageReportWitnessTest.java", new Allowance(counts(
                WholeCall.CATALOG_REPORT, 1, WholeCall.WHOLE_COST_SECTION, 2),
                "the same-process whole-report witnesses (sections as the whole report's slices with a second render's "
                        + "determinism; observed evidence as the coverage section's lines), run by "
                        + "the batch's writer in its warm JVM (SharedCatalogReport.writeWitnessed), in the class only "
                        + "without a shared file"));
        ALLOWANCES.put("KernelSpecCatalogConsistencyTest.java", new Allowance(counts(
                WholeCall.CATALOG_REPORT, 3, WholeCall.CATALOG_ISSUE_COUNT, 1, WholeCall.WHOLE_COST_SECTION, 1,
                WholeCall.OPERAND_DTYPE_CENSUS, 2),
                "the registration gate's export (kernelspec_gate.sh's cell export path, the gate's own render) and "
                        + "catalogReportsAreDeterministic's two renders, which run only without a shared file; "
                        + "kernelSpecsMatchOpTable's issue count, the one gate on the emission sweep's issues; its "
                        + "sectionReport helper takes the section by argument (delegation_projection); full and "
                        + "reference read SharedCatalogReport; the registry rows read the registration report"));
        ALLOWANCES.put("DeviceTypeLegalizationTest.java", new Allowance(counts(WholeCall.WHOLE_COST_SECTION, 1),
                "its coverage section is read after allowHelpers(false), a dispatch-epoch input: its own state, "
                        + "which no shared file describes"));
        ALLOWANCES.put("DelegationValueSweepTest.java", new Allowance(counts(
                WholeCall.DELEGATION_VALUE_SWEEP_EVERY_ROW, 1),
                "executing every vendor helper against native is its own subject, not a catalog read"));
        ALLOWANCES.put("OpBackendCoverageCensusTest.java", new Allowance(counts(
                WholeCall.CATALOG_REPORT, 1, WholeCall.PRIMITIVE_DECLARATION_REPORT, 1),
                "the op x backend census document is the whole catalog by subject (tools/coverage/collect.sh, one "
                        + "standalone JVM per backend): the report with its cell export, written before any assertion so "
                        + "a failed section still records what the artifact covers, and the primitive declaration report"));
        // The declaration report's readers: its text is cached per JVM (NativeOps_dsp_shared.cpp's
        // kernelSpecPrimitiveDeclarationReport), so each class pays the build once. The counts are today's call sites;
        // a new reader class fails here.
        Map<String, Integer> declarationReaders = new LinkedHashMap<>();
        declarationReaders.put("KernelPrimitiveConformanceTest.java", 9);
        declarationReaders.put("KernelPrimitiveAllLaneConformanceTest.java", 3);
        declarationReaders.put("KernelPrimitiveLaneTierTest.java", 2);
        declarationReaders.put("KernelPrimitiveValueTest.java", 2);
        declarationReaders.put("CentralRowGapKernelSpecLaneParityTest.java", 2);
        declarationReaders.put("KernelPrimitiveTransientLaneProbeTest.java", 2);
        declarationReaders.put("KernelSpecLaneTableCoherenceTest.java", 1);
        declarationReaders.put("BlockDecodeKernelSpecLaneParityTest.java", 1);
        declarationReaders.put("PoolRegionVocabularyTest.java", 1);
        declarationReaders.put("CtcLatticeLaneParityTest.java", 1);
        for (Map.Entry<String, Integer> reader : declarationReaders.entrySet())
            ALLOWANCES.put(reader.getKey(), new Allowance(counts(WholeCall.PRIMITIVE_DECLARATION_REPORT, reader.getValue()),
                    "reads the primitive declaration report, built once per JVM; no shared section carries it yet"));
    }

    /** Classes that touch SharedCatalogReport's sections without being consumers of a batch's file. */
    private static final Set<String> NOT_CONSUMERS = new LinkedHashSet<>(Arrays.asList(
            "SharedCatalogReport", "SharedCatalogReportWriterTest", "SharedCatalogReportDispatchGuardTest",
            "SharedCatalogReportBypassGuardTest"));

    private static final Map<String, String> SECTION_CONSTANTS = new LinkedHashMap<>();

    static {
        SECTION_CONSTANTS.put("FULL", SharedCatalogReport.FULL);
        SECTION_CONSTANTS.put("EXPORT", SharedCatalogReport.EXPORT);
        SECTION_CONSTANTS.put("CONSISTENCY", SharedCatalogReport.CONSISTENCY);
        SECTION_CONSTANTS.put("COVERAGE", SharedCatalogReport.COVERAGE);
        SECTION_CONSTANTS.put("REFERENCE", SharedCatalogReport.REFERENCE);
        SECTION_CONSTANTS.put("RUNTIME_AGREEMENT", SharedCatalogReport.RUNTIME_AGREEMENT);
        SECTION_CONSTANTS.put("CENSUS", SharedCatalogReport.CENSUS);
        SECTION_CONSTANTS.put("INVENTORY", SharedCatalogReport.INVENTORY);
    }

    private static final Pattern SECTION_READ = Pattern.compile("\\bSharedCatalogReport\\s*\\.\\s*("
            + String.join("|", SECTION_CONSTANTS.keySet()) + ")\\b");
    private static final Pattern SHARED_CENSUS = Pattern.compile("\\bSharedCatalogReport\\s*\\.\\s*useSharedCoverageCensus\\s*\\(");
    private static final Pattern BARE_WORD = Pattern.compile("[a-z_]*");

    /** Tests that assert what a JVM starts with: run_test_batch.sh may never run them in a shared fork. */
    private static final Set<String> FRESH_JVM_CLASSES = new LinkedHashSet<>(Arrays.asList(
            "KernelSpecContractCoverageStateTest", "SharedCatalogReportDispatchGuardTest"));

    /** What a shared-fork class may not do: change state the next class in its JVM would inherit. */
    private static final Pattern SHARED_FORK_MUTATION = Pattern.compile(
            "@Isolated\\b"
            + "|\\bEnvironment\\b|\\bgetEnvironment\\s*\\("
            + "|\\bSystem\\s*\\.\\s*(?:set|clear)Property\\s*\\("
            + "|\\bgetNativeOps\\s*\\(\\s*\\)\\s*\\.\\s*(?:set|enable|disable|clear|reset|toggle|install|register|force)"
            + "\\w*\\s*\\("
            + "|\\b(?:applyEnvironment|installCoverageCensus|setDynamicShapePlanEnabled|setDefaultDataTypes|setDataType"
            + "|setSegmentBackendOverride|setGraphExecutionMode|allowHelpers|setProfilingMode|setMaxThreads)\\s*\\("
            + "|\\b(?:DeviceProfileOverride|LanePin)\\b"
            + "|\\bOpCoverageLedgerBridge\\s*\\.\\s*setEnabled\\s*\\(");

    @Test
    void noClassReachesAWholeCatalogSweepOutsideItsAllowance() throws IOException {
        Path sources = root().resolve("platform-tests/src/test/java");
        List<String> violations = new ArrayList<>();
        for (Path file : javaFiles(sources)) {
            String name = file.getFileName().toString();
            if (name.equals(SharedCatalogReportBypassGuardTest.class.getSimpleName() + ".java")) continue;
            String code = code(new String(Files.readAllBytes(file), StandardCharsets.UTF_8));
            boolean installsSharedCensus = SHARED_CENSUS.matcher(code).find();
            Map<WholeCall, List<Integer>> found = new TreeMap<>();
            for (WholeCall call : WholeCall.values()) {
                if (call == WholeCall.ALL_COVERAGE_CELLS && installsSharedCensus) continue;
                Matcher m = call.pattern.matcher(code);
                while (m.find()) {
                    if (call == WholeCall.WHOLE_COST_SECTION) {
                        String argument = m.group(1).trim();
                        boolean literal = argument.startsWith("\"");
                        if (literal && !WHOLE_COST_SECTIONS.contains(argument)) continue;
                    }
                    found.computeIfAbsent(call, ignored -> new ArrayList<>()).add(lineOf(code, m.start()));
                }
            }
            Allowance allowance = ALLOWANCES.get(name);
            for (Map.Entry<WholeCall, List<Integer>> entry : found.entrySet()) {
                int allowed = allowance == null ? 0 : allowance.calls.getOrDefault(entry.getKey(), 0);
                if (entry.getValue().size() <= allowed) continue;
                violations.add(sources.relativize(file) + " lines " + entry.getValue() + ": " + entry.getValue().size()
                        + " " + entry.getKey() + " call(s), " + allowed + " allowed (" + entry.getKey().why + ")"
                        + (allowance == null ? "" : "; allowance: " + allowance.why));
            }
        }
        assertTrue(violations.isEmpty(), "whole-catalog sweeps outside SharedCatalogReport (read the section through "
                + "SharedCatalogReport and list the class in run_test_batch.sh SHARED_REPORT_CONSUMERS, or scope the "
                + "call):\n" + String.join("\n", violations));
    }

    @Test
    void everyClassThatReadsASharedSectionIsAConsumerOfIt() throws IOException {
        Path root = root();
        Map<String, Set<String>> listed = consumers(new String(
                Files.readAllBytes(root.resolve("tools/agent-workflow/run_test_batch.sh")), StandardCharsets.UTF_8));
        assertFalse(listed.isEmpty(), "run_test_batch.sh lists no SHARED_REPORT_CONSUMERS");
        Path sources = root.resolve("platform-tests/src/test/java");
        List<String> missing = new ArrayList<>();
        for (Path file : javaFiles(sources)) {
            String className = file.getFileName().toString().replaceFirst("\\.java$", "");
            if (NOT_CONSUMERS.contains(className)) continue;
            String code = code(new String(Files.readAllBytes(file), StandardCharsets.UTF_8));
            Set<String> reads = new LinkedHashSet<>();
            Matcher m = SECTION_READ.matcher(code);
            while (m.find()) reads.add(SECTION_CONSTANTS.get(m.group(1)));
            if (SHARED_CENSUS.matcher(code).find()) reads.add(SharedCatalogReport.CENSUS);
            if (reads.isEmpty()) continue;
            Set<String> sections = listed.getOrDefault(className, Collections.emptySet());
            Set<String> unlisted = reads.stream().filter(s -> !sections.contains(s))
                    .collect(Collectors.toCollection(LinkedHashSet::new));
            if (!unlisted.isEmpty())
                missing.add(className + " reads " + reads + " but SHARED_REPORT_CONSUMERS lists "
                        + (listed.containsKey(className) ? sections : "no entry") + "; missing " + unlisted);
        }
        assertTrue(missing.isEmpty(), "classes whose forks would render shared sections themselves:\n"
                + String.join("\n", missing));
    }

    /**
     * run_test_batch.sh runs a stage whose classes are all on SHARED_FORK_CLASSES in one JVM (-Dsurefire.reuseForks=true),
     * so a listed class inherits whatever the classes before it left behind. Fail closed: a listed class has exactly one
     * source, extends nothing (an unscanned base class's setup would run in the shared JVM), carries no @Isolated, makes
     * no state-changing call, and is not a test that assumes a fresh JVM.
     */
    @Test
    void everySharedForkClassLeavesProcessStateAlone() throws IOException {
        Path root = root();
        List<String> listed = sharedForkClasses(new String(
                Files.readAllBytes(root.resolve("tools/agent-workflow/run_test_batch.sh")), StandardCharsets.UTF_8));
        assertFalse(listed.isEmpty(), "run_test_batch.sh lists no SHARED_FORK_CLASSES");
        Path sources = root.resolve("platform-tests/src/test/java");
        Map<String, List<Path>> byName = new TreeMap<>();
        for (Path file : javaFiles(sources))
            byName.computeIfAbsent(file.getFileName().toString().replaceFirst("\\.java$", ""), k -> new ArrayList<>())
                    .add(file);
        List<String> problems = new ArrayList<>();
        for (String name : listed) {
            if (FRESH_JVM_CLASSES.contains(name)) {
                problems.add(name + " assumes a fresh JVM");
                continue;
            }
            List<Path> files = byName.getOrDefault(name, Collections.emptyList());
            if (files.size() != 1) {
                problems.add(name + ": " + files.size() + " source files named " + name + ".java, not one");
                continue;
            }
            Path file = files.get(0);
            String code = code(new String(Files.readAllBytes(file), StandardCharsets.UTF_8));
            List<String> hits = new ArrayList<>();
            Matcher base = Pattern.compile("\\bclass\\s+" + name + "\\s+extends\\s+(\\w+)").matcher(code);
            if (base.find()) hits.add("line " + lineOf(code, base.start()) + " extends " + base.group(1));
            Matcher m = SHARED_FORK_MUTATION.matcher(code);
            while (m.find()) hits.add("line " + lineOf(code, m.start()) + " " + m.group().trim());
            if (!hits.isEmpty()) problems.add(sources.relativize(file) + ": " + hits);
        }
        assertTrue(problems.isEmpty(), "SHARED_FORK_CLASSES entries that may not share a JVM (drop the entry, or move "
                + "the state change out of the class):\n" + String.join("\n", problems));
    }

    /** run_test_batch.sh's SHARED_FORK_CLASSES, in order. */
    private static List<String> sharedForkClasses(String script) {
        Matcher block = Pattern.compile("(?ms)^SHARED_FORK_CLASSES=\\(\\n(.*?)^\\)").matcher(script);
        assertTrue(block.find(), "run_test_batch.sh has no SHARED_FORK_CLASSES=( ... ) block");
        List<String> classes = new ArrayList<>();
        for (String raw : block.group(1).split("\n")) {
            String line = raw.trim();
            if (line.isEmpty() || line.startsWith("#")) continue;
            assertTrue(line.matches("[A-Za-z_][A-Za-z0-9_]*"), "malformed SHARED_FORK_CLASSES entry: " + line);
            classes.add(line);
        }
        return classes;
    }

    /** run_test_batch.sh's SHARED_REPORT_CONSUMERS: class -> the sections it reads. */
    private static Map<String, Set<String>> consumers(String script) {
        Matcher block = Pattern.compile("(?ms)^SHARED_REPORT_CONSUMERS=\\(\\n(.*?)^\\)").matcher(script);
        assertTrue(block.find(), "run_test_batch.sh has no SHARED_REPORT_CONSUMERS=( ... ) block");
        Map<String, Set<String>> consumers = new LinkedHashMap<>();
        for (String raw : block.group(1).split("\n")) {
            String line = raw.trim();
            if (line.isEmpty() || line.startsWith("#")) continue;
            int colon = line.indexOf(':');
            assertTrue(colon > 0, "malformed SHARED_REPORT_CONSUMERS entry: " + line);
            consumers.put(line.substring(0, colon),
                    new LinkedHashSet<>(Arrays.asList(line.substring(colon + 1).split(","))));
        }
        return consumers;
    }

    private static List<Path> javaFiles(Path sources) throws IOException {
        assertTrue(Files.isDirectory(sources), sources + " is not the platform-tests source tree");
        try (Stream<Path> walk = Files.walk(sources)) {
            return walk.filter(p -> p.toString().endsWith(".java")).sorted().collect(Collectors.toList());
        }
    }

    private static Path root() {
        Path candidate = Paths.get(System.getProperty("user.dir")).toAbsolutePath();
        while (candidate != null) {
            if (Files.isRegularFile(candidate.resolve("tools/agent-workflow/run_test_batch.sh"))) return candidate;
            candidate = candidate.getParent();
        }
        throw new IllegalStateException("the bypass guard reads the repository checkout's sources");
    }

    private static int lineOf(String code, int offset) {
        int line = 1;
        for (int i = 0; i < offset; i++) if (code.charAt(i) == '\n') line++;
        return line;
    }

    /**
     * {@code source} as code: comments removed (their line breaks kept, so line numbers hold), every string literal
     * reduced to its content when that is a bare word ([a-z_]*: a section or lane name, or empty) and to "?"
     * otherwise, char literals to a blank. So a call named inside a message string or a comment never counts.
     */
    static String code(String source) {
        StringBuilder out = new StringBuilder(source.length());
        int n = source.length();
        int i = 0;
        while (i < n) {
            char c = source.charAt(i);
            if (c == '/' && i + 1 < n && source.charAt(i + 1) == '/') {
                while (i < n && source.charAt(i) != '\n') i++;
            } else if (c == '/' && i + 1 < n && source.charAt(i + 1) == '*') {
                int end = source.indexOf("*/", i + 2);
                int stop = end < 0 ? n : end + 2;
                out.append(' ').append(lineBreaks(source, i, stop));
                i = stop;
            } else if (source.startsWith("\"\"\"", i)) {
                int end = source.indexOf("\"\"\"", i + 3);
                int stop = end < 0 ? n : end + 3;
                out.append("\"?\"").append(lineBreaks(source, i, stop));
                i = stop;
            } else if (c == '"') {
                StringBuilder literal = new StringBuilder();
                int j = i + 1;
                while (j < n && source.charAt(j) != '"' && source.charAt(j) != '\n') {
                    if (source.charAt(j) == '\\' && j + 1 < n) literal.append(source.charAt(j++));
                    literal.append(source.charAt(j++));
                }
                i = Math.min(n, j + 1);
                out.append('"').append(BARE_WORD.matcher(literal).matches() ? literal : "?").append('"');
            } else if (c == '\'') {
                int j = i + 1;
                while (j < n && source.charAt(j) != '\'' && source.charAt(j) != '\n') {
                    if (source.charAt(j) == '\\') j++;
                    j++;
                }
                i = Math.min(n, j + 1);
                out.append("' '");
            } else {
                out.append(c);
                i++;
            }
        }
        return out.toString();
    }

    private static String lineBreaks(String source, int from, int to) {
        StringBuilder breaks = new StringBuilder();
        for (int i = from; i < to; i++) if (source.charAt(i) == '\n') breaks.append('\n');
        return breaks.toString();
    }

    private static Map<WholeCall, Integer> counts(Object... callAndCount) {
        Map<WholeCall, Integer> counts = new LinkedHashMap<>();
        for (int i = 0; i < callAndCount.length; i += 2)
            counts.put((WholeCall) callAndCount[i], (Integer) callAndCount[i + 1]);
        return counts;
    }
}
