/*
 * Copyright (c) Eclipse Deeplearning4j
 * SPDX-License-Identifier: Apache-2.0
 */
package org.eclipse.deeplearning4j.nd4j.backends;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assertions.fail;

import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.attribute.FileTime;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.concurrent.TimeUnit;
import java.util.regex.Matcher;
import java.util.regex.Pattern;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import org.nd4j.common.tests.tags.TagNames;

/**
 * Contract of the shared lowering-ABI cmake engine for its "vulkan" row (INC-e19c86da9f8a, ADR-0115,
 * ruling (e)): the scripts are the authority, so this class only EXECUTES them. It runs the real
 * {@code CheckLoweringAbiClosure.cmake} and {@code GenerateLoweringAbi.cmake} (with {@code -DCONSUMER=vulkan})
 * from {@code <repo>/libnd4j/cmake} with {@code cmake -P} against {@code @TempDir} fixture trees and asserts the
 * exit code and the message text. It never reads or asserts on the repository's C++ source text.
 * {@code cmake} is resolved from PATH; when it is absent every test FAILS, none is skipped.
 * No Nd4j backend is loaded, hence {@code TagNames.BACKEND_FREE}.
 */
@Tag("source-lint")
@Tag(TagNames.BACKEND_FREE)
class VulkanLoweringAbiScriptContractTest {
    private static final int TIMEOUT_SECONDS = 120;
    private static final String GPU_PIN = "0123456789abcdef".repeat(2) + "01234567";
    private static final String CPU_PIN = "fedcba9876543210".repeat(2) + "fedcba98";
    private static final String OTHER_PIN = "b".repeat(40);

    private static final String PINS = "cmake/ManagedLlvmPins.cmake";
    private static final String PATCH = "cmake/patch_external_llvm_coexistence.cmake";
    private static final String GENERATOR = "cmake/SelectiveRenderingCore.cmake";
    private static final String CONFIG_IN = "include/config.h.in";
    private static final String ROOT = "include/graph/vulkan/Root.cpp";
    private static final String HELPER = "include/graph/vulkan/VulkanHelper.h";
    private static final String HASHED = "include/graph/Hashed.h";
    private static final String CUDA_ONLY = "include/memory/cuda/CudaOnly.h";
    private static final String CUDA_ONLY_INCLUDE = "#include \"memory/cuda/CudaOnly.h\"\n";

    private static final String FILES = "SD_LOWERING_FILES";
    private static final String ALLOWLIST = "SD_LOWERING_UNHASHED_ALLOWLIST";
    private static final String EXTERNAL_HAS = "SD_LOWERING_EXTERNAL_HAS_NAMES";
    private static final String MESSAGE_ONLY = "SD_LOWERING_GENERATOR_MESSAGE_ONLY_VARIABLES";
    private static final String FORBIDDEN_PREFIXES = "SD_LOWERING_FORBIDDEN_PREFIXES";
    private static final String FORBIDDEN_TOKENS = "SD_LOWERING_FORBIDDEN_TOKENS";
    private static final String TOKEN_EXEMPTIONS = "SD_LOWERING_FORBIDDEN_TOKEN_EXEMPTIONS";
    private static final String EMITTER = "include/mlir/passes/Base.h";
    private static final String BINDING = "include/graph/dispatch/Binding.h";
    private static final String DISPATCH = "include/graph/dispatch/";
    private static final String OUTSIDE_CODE = "outside comments and literals";

    /** The one admitted spelling of the variable gate; the data file and the fixture sources share it. */
    private static final String CANONICAL =
            "(defined(HAVE_VULKAN) && HAVE_VULKAN) || (defined(HAVE_LEVELZERO) && HAVE_LEVELZERO)";
    private static final String CLOSURE_FAILED = "Vulkan lowering ABI closure check FAILED";
    private static final String NOT_ADMITTED = "references config names that are neither gates nor value-hashed";

    private static final String CONFIG = "HAS_FLOAT=1\nDEFAULT_ENGINE=x\n";
    private static final List<String> SOURCES = List.of(PINS, PATCH, CONFIG_IN, ROOT, HELPER);
    private static final Pattern ABI = Pattern.compile("#define LIBND4J_VULKAN_LOWERING_ABI \"([0-9a-f]{64})\"");

    private static Boolean cmakeProbe;

    @TempDir Path temp;

    // ===== baseline =====================================================================================

    /** Every red and green row mutates this one tree, so it has to pass untouched. */
    @Test
    void baselineFixtureIsGreen() throws Exception {
        assertGreen(check(baseline()));
    }

    // ===== red rows: CheckLoweringAbiClosure.cmake (vulkan) fails configure =============================

    /** Red 1 (resolver): the pins file is listed in the data file, so the shared resolver stops first. */
    @Test
    void redListedPinsFileMissingFailsInTheResolver() throws Exception {
        assertFatal(check(baseline().drop(PINS)), "listed file is missing: " + PINS);
    }

    /** Red 1 (check): unlisted and absent, the check itself names both causes. */
    @Test
    void redUnlistedAndMissingPinsFileFailsTheCheck() throws Exception {
        Fixture tree = baseline().drop(PINS);
        tree.list(FILES).remove(PINS);
        assertViolation(check(tree), "toolchain identity input is not hashed: " + PINS,
                "toolchain pins file is missing: " + PINS);
    }

    /** Red 2: an empty pin, for each of the two pins. */
    @Test
    void redEmptyPinFails() throws Exception {
        Fixture tree = baseline().put(PINS, pins("", CPU_PIN));
        assertViolation(check(tree), "SD_MANAGED_LLVM_COMMIT_GPU is empty or not a 40-hex commit");
        tree.put(PINS, pins(GPU_PIN, ""));
        assertViolation(check(tree), "SD_MANAGED_LLVM_COMMIT_CPU is empty or not a 40-hex commit");
    }

    /** Red 3: the pins file is the single definition site, so another cmake file may not spell a pin. */
    @Test
    void redPinSpelledInAnotherCmakeFileFails() throws Exception {
        Fixture tree = baseline().put("cmake/Dependencies.cmake", "set(TRITON_LLVM_COMMIT \"" + GPU_PIN + "\")\n");
        assertViolation(check(tree), "cmake/Dependencies.cmake spells the SD_MANAGED_LLVM_COMMIT_GPU pin");
        tree.put("cmake/Dependencies.cmake", "set(TRITON_LLVM_COMMIT \"" + CPU_PIN + "\")\n");
        assertViolation(check(tree), "cmake/Dependencies.cmake spells the SD_MANAGED_LLVM_COMMIT_CPU pin");
    }

    /** Red 4: a lowering file includes a header that is neither hashed nor allowlisted. */
    @Test
    void redOutOfSetIncludeFails() throws Exception {
        Fixture tree = baseline().put("include/helpers/Unhashed.h", "#pragma once\n")
                .append(ROOT, "#include \"helpers/Unhashed.h\"\n");
        assertViolation(check(tree), "unhashed lowering input: include/helpers/Unhashed.h"
                + " (" + ROOT + " -> include/helpers/Unhashed.h)");
    }

    /** Red 5: an allowlist entry whose file is also hashed must be removed from the allowlist. */
    @Test
    void redAllowlistEntryThatIsAlsoHashedFails() throws Exception {
        Fixture tree = baseline();
        tree.list(ALLOWLIST).add(HASHED + "|fixture: hashed and allowlisted at once");
        assertViolation(check(tree), "allowlist entry is also hashed (remove the entry): " + HASHED);
    }

    /** Red 6: the header was reached (green), then the include goes away, so the entry is a stale ratchet. */
    @Test
    void redAllowlistEntryNoLongerReachedFails() throws Exception {
        Fixture tree = allowlistedCudaOnlyHeader();
        assertGreen(check(tree));
        tree.put(ROOT, tree.get(ROOT).replace(CUDA_ONLY_INCLUDE, ""));
        assertViolation(check(tree), "allowlist entry is no longer reached (remove the entry): " + CUDA_ONLY);
    }

    /**
     * Red 6 (twin): an explicit SD_LOWERING_FILES source no hashed file includes any more is a stale entry.
     * It would keep moving the ABI on edits to a file the lowering no longer reads, so the list stays exact.
     */
    @Test
    void redExplicitFileNoLongerReachedFails() throws Exception {
        Fixture tree = baseline();
        assertGreen(check(tree));
        tree.put(ROOT, tree.get(ROOT).replace("#include \"graph/Hashed.h\"\n", ""));
        assertViolation(check(tree), "explicit lowering input is no longer reached (remove the entry): " + HASHED);
    }

    /**
     * Red 7: a bare {@code #if HAVE_OPENVINO}. Conditions are normalized by deleting whitespace, which would
     * glue the keyword to a name that follows it directly ({@code #ifHAVE_OPENVINO}), so the bare form gets its
     * own row next to the {@code defined(...)} form below.
     */
    @Test
    void redBareIfOfAnUnadmittedConfigNameFails() throws Exception {
        Fixture tree = baseline().append(ROOT, "#if HAVE_OPENVINO\nint openvino();\n#endif\n");
        assertViolation(check(tree), ROOT + ": " + NOT_ADMITTED + ": HAVE_OPENVINO");
    }

    /** Red 7 (twin): the same name spelled {@code defined(...)}, so a failure of the bare row is the parsing, not the name. */
    @Test
    void redDefinedFormOfAnUnadmittedConfigNameFails() throws Exception {
        Fixture tree = baseline().append(ROOT, "#if defined(HAVE_OPENVINO) && HAVE_OPENVINO\nint openvino();\n#endif\n");
        assertViolation(check(tree), ROOT + ": " + NOT_ADMITTED + ": HAVE_OPENVINO");
    }

    /**
     * Red 8: HAS_FOO is not in the type universe, not #defined in the closure and not external. A body
     * reference, so the row isolates the name admission from the {@code #if} parsing.
     */
    @Test
    void redUnknownHasNameFails() throws Exception {
        Fixture tree = baseline().append(ROOT, "int hasFoo = HAS_FOO;\n");
        assertViolation(check(tree), ROOT + ": " + NOT_ADMITTED + ": HAS_FOO");
    }

    /** Red 9: the variable gate outside the canonical disjunct. */
    @Test
    void redBareInnerVariableGateFails() throws Exception {
        Fixture tree = baseline()
                .append(ROOT, "#if defined(HAVE_LEVELZERO) && HAVE_LEVELZERO\nint levelZero();\n#endif\n");
        assertViolation(check(tree), ROOT + ": " + NOT_ADMITTED + ": HAVE_LEVELZERO");
    }

    /** Red 10: the canonical disjunct, negated. */
    @Test
    void redNegatedCanonicalDisjunctFails() throws Exception {
        Fixture tree = baseline().append(ROOT, "#if !(" + CANONICAL + ")\nint fallback();\n#endif\n");
        assertViolation(check(tree), ROOT + ": negated variable-gate form");
    }

    /** Red 11: a quoted include that resolves nowhere is a typo or a new directory. */
    @Test
    void redUnresolvedQuotedIncludeFails() throws Exception {
        Fixture tree = baseline().append(ROOT, "#include \"NoSuchHeader.h\"\n");
        assertViolation(check(tree), "unresolved include \"NoSuchHeader.h\"");
    }

    /** Red 12: the {@code .hXX} extension is globbed in hashed directories, but an unhashed one is still red. */
    @Test
    void redHxxIncludeOfAnUnhashedFileFails() throws Exception {
        Fixture tree = baseline().put("include/helpers/Unhashed.hXX", "#pragma once\n")
                .append(ROOT, "#include \"helpers/Unhashed.hXX\"\n");
        assertViolation(check(tree), "unhashed lowering input: include/helpers/Unhashed.hXX");
    }

    /** Red 13: the header generator reads an SD_ variable whose value LOWERING_CONFIG_FILE does not record. */
    @Test
    void redGeneratorReadingAnUnrecordedVariableFails() throws Exception {
        Fixture tree = baseline().append(GENERATOR, "message(STATUS \"${SD_FOO}\")\n");
        assertViolation(check(tree), GENERATOR + " reads SD_ variables whose values are not recorded: SD_FOO");
    }

    /** Red 14: the header generator reads a source file that is not hashed. */
    @Test
    void redGeneratorReadingAnUnhashedSourceFileFails() throws Exception {
        Fixture tree = baseline().put("include/other/Unhashed.h", "#pragma once\n")
                .append(GENERATOR, "file(READ \"${CMAKE_CURRENT_SOURCE_DIR}/include/other/Unhashed.h\" _other)\n");
        assertViolation(check(tree), GENERATOR + " reads an unhashed source file: include/other/Unhashed.h");
    }

    /** Red 15: a bare SD_ name in an if() condition is a generator read too (SelectiveRenderingCore.cmake:195 style). */
    @Test
    void redGeneratorBareIfOfAnUnrecordedVariableFails() throws Exception {
        Fixture tree = baseline().append(GENERATOR, "if(SD_FOO_SWITCH AND SD_FIXTURE_LOCAL)\nendif()\n");
        assertViolation(check(tree), GENERATOR + " reads SD_ variables whose values are not recorded: SD_FOO_SWITCH");
    }

    /** Red 16: a message-only entry no generator reads any more is stale (ratchet). */
    @Test
    void redStaleMessageOnlyEntryFails() throws Exception {
        Fixture tree = baseline();
        tree.list(MESSAGE_ONLY).add("SD_NEVER_READ|fixture: no generator reads it");
        assertViolation(check(tree), "message-only entry is no longer read by any generator (remove the entry): SD_NEVER_READ");
    }

    /** Red 17: an external HAS_ entry the closure no longer references is stale (ratchet). */
    @Test
    void redStaleExternalHasEntryFails() throws Exception {
        Fixture tree = baseline();
        tree.list(EXTERNAL_HAS).add("HAS_FIXTURE_LIBFLAG|fixture: a third-party flag nothing reads");
        assertViolation(check(tree), "external HAS_ entry is no longer referenced (remove the entry): HAS_FIXTURE_LIBFLAG");
    }

    /**
     * Red 18: the hashed set is include-closed. A file hashed whole by a glob directory is linked lowering code
     * that no root includes, so its own includes are walked too: an unhashed header it includes fails.
     */
    @Test
    void redGlobHashedFileIncludingAnUnhashedHeaderFails() throws Exception {
        Fixture tree = baseline().put("include/helpers/Unhashed.h", "#pragma once\n")
                .append("include/mlir/passes/Base.h", "#include \"helpers/Unhashed.h\"\n");
        assertViolation(check(tree), "unhashed lowering input: include/helpers/Unhashed.h"
                + " (include/mlir/passes/Base.h -> include/helpers/Unhashed.h)");
    }

    /** Red 19: a hashed file no root includes is judged by the config-name rule as well. */
    @Test
    void redHashedNonRootFileReferencingAnUnadmittedConfigNameFails() throws Exception {
        Fixture tree = baseline().append("include/mlir/passes/Base.h", "#if HAVE_OPENVINO\nint openvino();\n#endif\n");
        assertViolation(check(tree), "include/mlir/passes/Base.h: " + NOT_ADMITTED + ": HAVE_OPENVINO");
    }

    /** Green with Red 18's control: the same include passes once the header it reaches is hashed. */
    @Test
    void greenGlobHashedFileIncludingAHashedHeader() throws Exception {
        Fixture tree = baseline().put("include/helpers/Unhashed.h", "#pragma once\n")
                .append("include/mlir/passes/Base.h", "#include \"helpers/Unhashed.h\"\n");
        tree.list(FILES).add("include/helpers/Unhashed.h");
        assertGreen(check(tree));
    }

    /**
     * Green: a file hashed because the header generator reads it as text starts no walk, so what it
     * includes is no lowering input while nothing compiled reaches it.
     */
    @Test
    void greenGeneratorInputIncludingAnUnhashedHeader() throws Exception {
        Fixture tree = baseline().put("include/helpers/Unhashed.h", "#pragma once\n")
                .append("include/types/types.h", "#include \"helpers/Unhashed.h\"\n");
        assertGreen(check(tree));
    }

    /** Red 20 (the green above's control): once a root includes the generator input, its includes are walked. */
    @Test
    void redGeneratorInputReachedByARootIncludingAnUnhashedHeaderFails() throws Exception {
        Fixture tree = baseline().put("include/helpers/Unhashed.h", "#pragma once\n")
                .append("include/types/types.h", "#include \"helpers/Unhashed.h\"\n")
                .append(ROOT, "#include \"types/types.h\"\n");
        assertViolation(check(tree), "unhashed lowering input: include/helpers/Unhashed.h");
    }

    /** Green with Red 16's control: a message-only entry the generator does read only in message() passes. */
    @Test
    void greenMessageOnlyVariableReadInAMessage() throws Exception {
        Fixture tree = baseline().append(GENERATOR, "if(SD_FIXTURE_DIAGNOSTICS)\n  message(STATUS \"diag\")\nendif()\n");
        tree.list(MESSAGE_ONLY).add("SD_FIXTURE_DIAGNOSTICS|fixture: gates only message(STATUS)");
        assertGreen(check(tree));
    }

    // ===== green rows: the check passes ====================================================================

    /** Green 1: the canonical disjunct, also with different whitespace (whitespace is ignored). */
    @Test
    void greenCanonicalDisjunct() throws Exception {
        String spaced = "#  if\t(defined(HAVE_VULKAN)&&HAVE_VULKAN)||(defined(HAVE_LEVELZERO)&&HAVE_LEVELZERO)\n"
                + "int spaced();\n#endif\n";
        Fixture tree = baseline().append(ROOT, "#if " + CANONICAL + "\nint gated();\n#endif\n" + spaced);
        assertGreen(check(tree));
    }

    /** Green 2: the shared gate, the constant gate HAVE_MLIR around the canonical disjunct. */
    @Test
    void greenMlirGateAroundCanonicalDisjunct() throws Exception {
        Fixture tree = baseline().append(ROOT,
                "#if defined(HAVE_MLIR) && HAVE_MLIR && (" + CANONICAL + ")\nint mlirGated();\n#endif\n");
        assertGreen(check(tree));
    }

    /**
     * Green 3: an allowlisted conditional-only header. It is not expanded, so the missing include and the
     * unadmitted name inside it do not count.
     */
    @Test
    void greenAllowlistedConditionalOnlyHeader() throws Exception {
        assertGreen(check(allowlistedCudaOnlyHeader()));
    }

    /** Green 4: CRLF checkouts of the lowering files. */
    @Test
    void greenCrlfFile() throws Exception {
        Fixture tree = baseline().append(ROOT, "#if " + CANONICAL + "\nint gated();\n#endif\n");
        tree.put(ROOT, crlf(tree.get(ROOT))).put(HELPER, crlf(tree.get(HELPER)));
        assertGreen(check(tree));
    }

    /** Green 5: {@code ./generic/X.h} resolves relative to the includer, where no include root reaches it. */
    @Test
    void greenQuotedRelativeIncludeWithDotSlash() throws Exception {
        String header = "include/graph/vulkan/generic/X.h";
        Fixture tree = baseline().put(header, "#pragma once\n").append(ROOT, "#include \"./generic/X.h\"\n");
        tree.list(FILES).add(header);
        assertGreen(check(tree));
    }

    /** Green 6: {@code <mlir/passes/Y.h>} is in-tree and hashed, {@code <mlir/Pass/Pass.h>} is toolchain-external. */
    @Test
    void greenInTreeMlirPassesAndExternalMlirPass() throws Exception {
        Fixture tree = baseline().put("include/mlir/passes/Y.h", "#pragma once\n")
                .append(ROOT, "#include <mlir/passes/Y.h>\n#include <mlir/Pass/Pass.h>\n");
        assertGreen(check(tree));
    }

    /** Green 7: HAS_SYMS is on the external list (libbfd), so the HAS_ namespace rule lets it through. */
    @Test
    void greenExternalHasName() throws Exception {
        Fixture tree = baseline().append(ROOT, "int bfdFlag = HAS_SYMS;\n");
        tree.list(EXTERNAL_HAS).add("HAS_SYMS|libbfd section flag from bfd.h, read by the backtrace code");
        assertGreen(check(tree));
    }

    // ===== check 6: forbidden prefixes, check 7: forbidden tokens (ADR-0192) ===============================

    /** Red 21: an emitter file reaches a header under a forbidden prefix, even though that header is hashed. */
    @Test
    void redForbiddenPrefixReachedFails() throws Exception {
        Fixture tree = baseline().put(BINDING, "#pragma once\n")
                .append(EMITTER, "#include \"graph/dispatch/Binding.h\"\n");
        tree.list(FILES).add(BINDING);
        tree.list(FORBIDDEN_PREFIXES).add(DISPATCH);
        assertViolation(check(tree), "lowering reaches forbidden " + DISPATCH + ": " + EMITTER + " -> " + BINDING);
    }

    /** Red 22: a forbidden-prefix file named by the explicit list fails even when nothing reaches it. */
    @Test
    void redForbiddenPrefixHashedFails() throws Exception {
        Fixture tree = baseline().put(BINDING, "#pragma once\n");
        tree.list(FILES).add(BINDING);
        tree.list(FORBIDDEN_PREFIXES).add(DISPATCH);
        assertViolation(check(tree), "lowering reaches forbidden " + DISPATCH + ": " + BINDING);
    }

    /** Red 23: a forbidden prefix names a directory, so it ends in '/'. */
    @Test
    void redForbiddenPrefixWithoutSlashFails() throws Exception {
        Fixture tree = baseline();
        tree.list(FORBIDDEN_PREFIXES).add("include/graph/dispatch");
        assertViolation(check(tree), "forbidden prefix does not name a directory");
    }

    /** Green with Red 21's control: the same tree passes while no prefix is forbidden. */
    @Test
    void greenDispatchHeaderWithoutForbiddenPrefix() throws Exception {
        Fixture tree = baseline().put(BINDING, "#pragma once\n")
                .append(EMITTER, "#include \"graph/dispatch/Binding.h\"\n");
        tree.list(FILES).add(BINDING);
        assertGreen(check(tree));
    }

    /** Red 24: emitter code names a forbidden identifier. */
    @Test
    void redForbiddenTokenInEmitterCodeFails() throws Exception {
        Fixture tree = baseline().append(EMITTER, "inline int flag() { return Environment::flag(); }\n");
        tree.list(FORBIDDEN_TOKENS).add("Environment|fixture: the process configuration");
        assertViolation(check(tree), EMITTER + " names Environment " + OUTSIDE_CODE + ": fixture: the process configuration");
    }

    /** Red 25: a quoted include is code: its target counts although it is spelled between quotes. */
    @Test
    void redForbiddenTokenInQuotedIncludeFails() throws Exception {
        String header = "include/system/Environment.h";
        Fixture tree = baseline().put(header, "#pragma once\n").append(EMITTER, "#include \"system/Environment.h\"\n");
        tree.list(FILES).add(header);
        tree.list(FORBIDDEN_TOKENS).add("Environment|fixture: the process configuration");
        assertViolation(check(tree), EMITTER + " names Environment " + OUTSIDE_CODE);
    }

    /**
     * Green 8: the identifiers appear only in comments, string and character literals (a // inside a string, an
     * escaped quote, a '"' literal before more code), as parts of longer identifiers, and in a lowering root that
     * is not an emitter directory.
     */
    @Test
    void greenForbiddenTokensOutsideEmitterCode() throws Exception {
        Fixture tree = baseline().append(EMITTER, "// Environment and getenv in a line comment\n"
                + "/* Environment in a\n * block comment ** with stars */\n"
                + "inline const char* text() { return \"getenv // Environment\"; }\n"
                + "inline const char* escaped() { return \"\\\" Environment \\\"\"; }\n"
                + "inline char quote() { return '\"'; }\n"
                + "inline int fegetenvLike(int fegetenv_probe) { return fegetenv_probe; }\n"
                + "inline int EnvironmentLike = 0;\n")
                .append(ROOT, "inline const char* rootReads() { return getenv(nullptr); }\n");
        tree.list(FORBIDDEN_TOKENS).addAll(List.of("Environment|fixture: the process configuration",
                "getenv|fixture: an environment variable"));
        assertGreen(check(tree));
    }

    /** Green 9: an exemption admits exactly its file and identifier. */
    @Test
    void greenExemptedForbiddenToken() throws Exception {
        Fixture tree = baseline().append(EMITTER, "inline const char* trace() { return getenv(nullptr); }\n");
        tree.list(FORBIDDEN_TOKENS).add("getenv|fixture: an environment variable");
        tree.list(TOKEN_EXEMPTIONS).add(EMITTER + "|getenv|fixture: a debug trace");
        assertGreen(check(tree));
    }

    /** Red 26: an exemption whose file no longer names the identifier is stale (ratchet). */
    @Test
    void redStaleTokenExemptionFails() throws Exception {
        Fixture tree = baseline();
        tree.list(FORBIDDEN_TOKENS).add("getenv|fixture: an environment variable");
        tree.list(TOKEN_EXEMPTIONS).add(EMITTER + "|getenv|fixture: a debug trace");
        assertViolation(check(tree), "forbidden token exemption is no longer used (remove the entry): " + EMITTER + "|getenv");
    }

    // ===== digest rows: GenerateLoweringAbi.cmake (vulkan) ==================================================

    /** Digest 1: the patch script is a hashed toolchain member. */
    @Test
    void digestChangesWhenThePatchScriptChanges() throws Exception {
        Fixture tree = baseline();
        String before = abiOf(tree, "patch-before", CONFIG);
        tree.put(PATCH, "# Fixture patch script, edited.\n");
        assertNotEquals(before, abiOf(tree, "patch-after", CONFIG), "the patch script must be part of the ABI");
    }

    /** Digest 2: the managed LLVM pin is a hashed toolchain member. */
    @Test
    void digestChangesWhenAPinChanges() throws Exception {
        Fixture tree = baseline();
        String before = abiOf(tree, "pin-before", CONFIG);
        tree.put(PINS, pins(OTHER_PIN, CPU_PIN));
        assertNotEquals(before, abiOf(tree, "pin-after", CONFIG), "the managed LLVM pin must be part of the ABI");
    }

    /** Digest 3: one config line, the HAS_ value row and the DEFAULT_ENGINE row, each changes the ABI. */
    @Test
    void digestChangesWhenAConfigLineChanges() throws Exception {
        Fixture tree = baseline();
        String base = abiOf(tree, "config-base", CONFIG);
        String hasValue = abiOf(tree, "config-has", CONFIG.replace("HAS_FLOAT=1", "HAS_FLOAT=0"));
        String engine = abiOf(tree, "config-engine", CONFIG.replace("DEFAULT_ENGINE=x", "DEFAULT_ENGINE=y"));
        assertNotEquals(base, hasValue, "the recorded HAS_ value must be part of the ABI");
        assertNotEquals(base, engine, "the recorded DEFAULT_ENGINE must be part of the ABI");
    }

    /** Digest 4: CRLF and LF checkouts of identical sources and config agree. */
    @Test
    void digestIgnoresLineEndingStyle() throws Exception {
        Fixture tree = baseline();
        String lf = abiOf(tree, "eol-lf", CONFIG);
        tree.put(ROOT, crlf(tree.get(ROOT))).put(HELPER, crlf(tree.get(HELPER)));
        assertEquals(lf, abiOf(tree, "eol-crlf", crlf(CONFIG)), "CRLF and LF checkouts must produce the same ABI");
    }

    /** Digest 5: an unchanged input does not rewrite the header (that would recompile the cache). */
    @Test
    void digestLeavesTheHeaderUntouchedWhenNothingChanged() throws Exception {
        Fixture tree = baseline();
        Path header = temp.resolve("out").resolve("stable.h");
        assertEquals(0, generate(tree, header, CONFIG, SOURCES).code);
        // A fixed old mtime stays detectable on coarse-timestamp file systems.
        FileTime sentinel = FileTime.fromMillis(1_000_000_000_000L);
        Files.setLastModifiedTime(header, sentinel);
        String before = text(header);
        assertEquals(0, generate(tree, header, CONFIG, SOURCES).code);
        assertEquals(sentinel.toMillis(), Files.getLastModifiedTime(header).toMillis(),
                "an unchanged lowering must not rewrite the header");
        assertEquals(before, text(header));
        // Control: the sentinel does expose a rewrite when an input really changes.
        tree.append(ROOT, "int changed();\n");
        assertEquals(0, generate(tree, header, CONFIG, SOURCES).code);
        assertNotEquals(sentinel.toMillis(), Files.getLastModifiedTime(header).toMillis(),
                "a changed input must rewrite the header");
    }

    /** Digest 6: a toolchain identity input missing from the list file fails and writes no header. */
    @Test
    void digestFailsWhenAToolchainMemberIsNotListed() throws Exception {
        Fixture tree = baseline();
        for (String member : List.of(PINS, PATCH)) {
            List<String> listed = new ArrayList<>(SOURCES);
            listed.remove(member);
            Path header = temp.resolve("out").resolve("missing-" + member.replace('/', '_') + ".h");
            assertFatal(generate(tree, header, CONFIG, listed), "toolchain identity input is not hashed: " + member);
            assertFalse(Files.exists(header), "a failed digest must not leave a header behind: " + member);
        }
    }

    /** Digest 7: the informational toolchain define keeps its ';' separators (no CMake list re-expansion). */
    @Test
    void toolchainDefineKeepsItsSeparators() throws Exception {
        Fixture tree = baseline();
        Path header = temp.resolve("out").resolve("toolchain.h");
        assertEquals(0, generate(tree, header, CONFIG, SOURCES).code);
        String text = text(header);
        assertTrue(text.contains("#define LIBND4J_VULKAN_LOWERING_TOOLCHAIN \"llvm=" + GPU_PIN + ";patches="),
                "the toolchain define lost its separators:\n" + text);
        assertTrue(text.contains(";scfZeroTripPatch=ON\""), "the toolchain define lost its separators:\n" + text);
    }

    // ===== build-graph row (landing condition 1) =========================================================

    /**
     * The production wiring, sd_lowering_add_abi_command from the REAL LoweringAbiSourceSet.cmake, in a
     * LANGUAGES NONE fixture project. The configuration is written at GENERATE time from a $<TARGET_PROPERTY> genex,
     * and the definition is set on the target AFTER the call. The digest:
     * - re-runs and changes when that definition flips;
     * - does not re-run when nothing changed.
     */
    @Test
    void buildGraphRerunsTheDigestWhenAGenerateTimeDefinitionChanges() throws Exception {
        Fixture tree = baseline();
        tree.write();
        Path project = store(temp.resolve("graph-project").resolve("CMakeLists.txt"),
                "cmake_minimum_required(VERSION 3.15)\nproject(lowering_abi_fixture NONE)\n"
                + "include(\"" + cmakePath(realScript("LoweringAbiSourceSet.cmake")) + "\")\n"
                + "add_custom_target(lowering_defs)\n"
                + "set(_cfg \"HAS_FLOAT=$<IF:$<IN_LIST:HAS_FLOAT,$<TARGET_PROPERTY:lowering_defs,COMPILE_DEFINITIONS>>,1,0>\\n"
                + "DEFAULT_ENGINE=x\\n\")\n"
                + "sd_lowering_add_abi_command(vulkan \"" + cmakePath(tree.libnd4j) + "\" \"${CMAKE_BINARY_DIR}\" \"${_cfg}\""
                + " fixture_lowering_abi " + String.join(" ", SOURCES) + ")\n"
                + "if(FIXTURE_HAS_FLOAT)\n"
                + "  set_property(TARGET lowering_defs PROPERTY COMPILE_DEFINITIONS HAS_FLOAT)\n"
                + "endif()\n").getParent();
        Path build = temp.resolve("graph-build");
        Path header = build.resolve("include").resolve("vulkan_lowering_abi.h");
        Path config = build.resolve("vulkan_lowering_config.txt");

        configureAndBuild(project, build, "-DFIXTURE_HAS_FLOAT=ON");
        assertEquals("HAS_FLOAT=1\nDEFAULT_ENGINE=x\n", text(config), "a definition added after the call must count");
        String on = abiIn(header);

        // No mtime is forged: the header must stay newer than every input, so the only thing that can re-run the
        // command below is a real DEPENDS edge on the generate-time config file.
        FileTime built = Files.getLastModifiedTime(header);
        FileTime configTime = Files.getLastModifiedTime(config);
        configureAndBuild(project, build, "-DFIXTURE_HAS_FLOAT=ON");
        assertEquals(configTime, Files.getLastModifiedTime(config), "an unchanged configuration must not rewrite the config file");
        assertEquals(built, Files.getLastModifiedTime(header), "an unchanged configuration must not re-run the digest");
        assertEquals(on, abiIn(header));

        // Coarse (1 s) file-system timestamps: the rewritten config file must be strictly newer than the header.
        Thread.sleep(1_100L);
        configureAndBuild(project, build, "-DFIXTURE_HAS_FLOAT=OFF");
        assertEquals("HAS_FLOAT=0\nDEFAULT_ENGINE=x\n", text(config));
        assertNotEquals(on, abiIn(header), "a flipped generate-time definition must re-run the digest with a new value");
    }

    private void configureAndBuild(Path project, Path build, String define) throws Exception {
        Result configure = runCommand(List.of("cmake", "-S", project.toString(), "-B", build.toString(), define));
        assertEquals(0, configure.code, configure.output);
        Result built = runCommand(List.of("cmake", "--build", build.toString(), "--target", "fixture_lowering_abi"));
        assertEquals(0, built.code, built.output);
    }

    private static String abiIn(Path header) throws IOException {
        Matcher matcher = ABI.matcher(text(header));
        assertTrue(matcher.find(), "no 64-hex LIBND4J_VULKAN_LOWERING_ABI in:\n" + text(header));
        return matcher.group(1);
    }

    /** CMake reads '\' as an escape inside quoted arguments; forward slashes work on every platform. */
    private static String cmakePath(Path path) {
        return path.toAbsolutePath().toString().replace('\\', '/');
    }

    // ===== running cmake ===================================================================================

    private Result check(Fixture tree) throws Exception {
        tree.write();
        return runCmake(realScript("CheckLoweringAbiClosure.cmake"), "-DCONSUMER=vulkan",
                "-DSOURCE_ROOT=" + tree.libnd4j, "-DDATA_FILE=" + tree.dataFile());
    }

    private Result generate(Fixture tree, Path header, String config, List<String> listed) throws Exception {
        tree.write();
        String stem = header.getFileName().toString();
        Path sources = store(temp.resolve("inputs").resolve("sources-" + stem + ".txt"),
                String.join("\n", listed) + "\n");
        Path configFile = store(temp.resolve("inputs").resolve("config-" + stem + ".txt"), config);
        Files.createDirectories(header.getParent());
        return runCmake(realScript("GenerateLoweringAbi.cmake"), "-DCONSUMER=vulkan",
                "-DOUT_FILE=" + header, "-DSOURCE_ROOT=" + tree.libnd4j,
                "-DLOWERING_SOURCES_FILE=" + sources, "-DLOWERING_CONFIG_FILE=" + configFile);
    }

    /** Runs the generator over {@link #SOURCES} and returns the LIBND4J_VULKAN_LOWERING_ABI string. */
    private String abiOf(Fixture tree, String tag, String config) throws Exception {
        Path header = temp.resolve("out").resolve(tag + ".h");
        Result result = generate(tree, header, config, SOURCES);
        assertEquals(0, result.code, result.output);
        Matcher matcher = ABI.matcher(text(header));
        assertTrue(matcher.find(), "no 64-hex LIBND4J_VULKAN_LOWERING_ABI in the generated header:\n" + text(header));
        return matcher.group(1);
    }

    private Result runCmake(Path script, String... defines) throws Exception {
        List<String> command = new ArrayList<>();
        command.add("cmake");
        command.addAll(List.of(defines));
        command.add("-P");
        command.add(script.toString());
        return runCommand(command);
    }

    private Result runCommand(List<String> command) throws Exception {
        assertTrue(cmakeRuns(), "cmake must be on PATH to execute the Vulkan lowering-ABI scripts (ruling (e)); "
                + "this test fails instead of skipping when it is absent");
        Path logs = Files.createDirectories(temp.resolve("logs"));
        Path log = Files.createTempFile(logs, "cmake-", ".log");
        Process process = new ProcessBuilder(command).directory(temp.toFile())
                .redirectErrorStream(true).redirectOutput(log.toFile()).start();
        if (!process.waitFor(TIMEOUT_SECONDS, TimeUnit.SECONDS)) {
            process.destroyForcibly();
            fail(String.join(" ", command) + " exceeded " + TIMEOUT_SECONDS + " seconds");
        }
        return new Result(process.exitValue(), new String(Files.readAllBytes(log), StandardCharsets.UTF_8));
    }

    private static boolean cmakeRuns() throws InterruptedException {
        if (cmakeProbe == null) {
            try {
                Process process = new ProcessBuilder("cmake", "--version").redirectErrorStream(true).start();
                process.getInputStream().readAllBytes();
                boolean finished = process.waitFor(30, TimeUnit.SECONDS);
                if (!finished) {
                    process.destroyForcibly();
                }
                cmakeProbe = finished && process.exitValue() == 0;
            } catch (IOException cmakeAbsent) {
                cmakeProbe = Boolean.FALSE;
            }
        }
        return cmakeProbe;
    }

    /** The real scripts live in {@code <repo>/libnd4j/cmake}; walk up from the cwd (platform-tests) to find it. */
    private static Path realScript(String name) {
        Path start = Path.of("").toAbsolutePath();
        for (Path dir = start; dir != null; dir = dir.getParent()) {
            if (Files.exists(dir.resolve("libnd4j/cmake/MainBuildFlow.cmake"))) {
                Path script = dir.resolve("libnd4j/cmake").resolve(name);
                assertTrue(Files.isRegularFile(script), "the real script is missing: " + script);
                return script;
            }
        }
        throw new AssertionError("Run from the deeplearning4j checkout/platform-tests: no "
                + "libnd4j/cmake/MainBuildFlow.cmake above " + start);
    }

    // ===== assertions ======================================================================================

    private static void assertGreen(Result result) {
        assertEquals(0, result.code, result.output);
        assertTrue(result.flat().contains("all covered"), "no 'all covered' status line in:\n" + result.output);
    }

    /** The closure check's own violation list: exit != 0, the FAILED header, then every cause. */
    private static void assertViolation(Result result, String... causes) {
        assertNotEquals(0, result.code, "the check must fail closed, but exited 0:\n" + result.output);
        assertTrue(result.flat().contains(CLOSURE_FAILED), "no closure-check violation list in:\n" + result.output);
        assertCauses(result, causes);
    }

    /** A FATAL_ERROR raised outside the violation list (the shared resolver, the digest generator). */
    private static void assertFatal(Result result, String... causes) {
        assertNotEquals(0, result.code, "cmake must fail closed, but exited 0:\n" + result.output);
        assertCauses(result, causes);
    }

    /** CMake wraps long message paragraphs, so every cause is matched on whitespace-collapsed output. */
    private static void assertCauses(Result result, String... causes) {
        String flat = result.flat();
        for (String cause : causes) {
            assertTrue(flat.contains(cause), "expected '" + cause + "' in the cmake output:\n" + result.output);
        }
    }

    // ===== fixture =========================================================================================

    private static String pins(String gpu, String cpu) {
        return "set(SD_MANAGED_LLVM_COMMIT_GPU \"" + gpu + "\")\nset(SD_MANAGED_LLVM_COMMIT_CPU \"" + cpu + "\")\n";
    }

    private static String crlf(String text) {
        return text.replace("\n", "\r\n");
    }

    private static Path store(Path path, String text) throws IOException {
        Files.createDirectories(path.getParent());
        Files.write(path, text.getBytes(StandardCharsets.UTF_8));
        return path;
    }

    private static String text(Path path) throws IOException {
        return new String(Files.readAllBytes(path), StandardCharsets.UTF_8);
    }

    /** The baseline plus the allowlisted conditional-only header, reached from the root. */
    private Fixture allowlistedCudaOnlyHeader() {
        Fixture tree = baseline();
        tree.put(CUDA_ONLY, "#pragma once\n#include \"CudaMissing.h\"\nint cudaOnly = HAVE_OPENVINO;\n");
        tree.list(ALLOWLIST).add(CUDA_ONLY + "|reached only under SD_CUDA, never compiled into a lowering TU");
        tree.append(ROOT, CUDA_ONLY_INCLUDE);
        return tree;
    }

    /** A small tree in the staged data-file schema that passes the closure check as written. */
    private Fixture baseline() {
        Fixture tree = new Fixture(temp);
        tree.put(PINS, pins(GPU_PIN, CPU_PIN))
                .put(PATCH, "# Fixture patch script.\n")
                .put("cmake/PostBuild.cmake", "# Fixture type-macro source: literal availability tokens.\n"
                        + "#define HAS_FLOAT 1\n#define HAS_DOUBLE 1\n")
                .put("cmake/TypeValidation.cmake", "# Fixture type-macro source: per-target definitions.\n"
                        + "set(FIXTURE_DEFINITION HAS_INT32)\n")
                .put(GENERATOR, "# Fixture header generator: recorded SD_ variables and one hashed source only.\n"
                        + "set(SD_FIXTURE_LOCAL ok)\n"
                        + "message(STATUS \"${SD_TYPES_LIST} ${SD_TYPE_PROFILE} ${SD_ENABLE_SEMANTIC_FILTERING}"
                        + " ${SD_SELECTIVE_TYPES} ${SD_FIXTURE_LOCAL}\")\n"
                        + "file(READ \"${CMAKE_CURRENT_SOURCE_DIR}/include/types/types.h\" _fixture_types)\n")
                .put(CONFIG_IN, "#ifndef LIBND4J_CONFIG_H\n#define LIBND4J_CONFIG_H\n"
                        + "#cmakedefine01 HAVE_VULKAN\n#cmakedefine01 HAVE_MLIR\n#cmakedefine01 HAVE_LEVELZERO\n"
                        + "#cmakedefine01 HAVE_OPENVINO\n#cmakedefine01 HAVE_CUTLASS\n#cmakedefine DEFAULT_ENGINE\n"
                        + "#endif\n")
                .put("include/types/types.h", "#pragma once\n")
                .put("include/mlir/passes/Base.h", "#pragma once\n")
                .put(HASHED, "#pragma once\nint hashed();\n")
                .put(HELPER, "#pragma once\nint helper();\n")
                .put(ROOT, "// Fixture lowering root.\n"
                        + "#include \"VulkanHelper.h\"\n"
                        + "#include \"graph/Hashed.h\"\n"
                        + "#include <vector>\n"
                        + "#if defined(HAS_FLOAT) && HAS_FLOAT\n"
                        + "int floatLowering();\n"
                        + "#endif\n"
                        + "int doubleLowering = HAS_DOUBLE;\n"
                        + "int lowerRoot() { return helper(); }\n");
        tree.list("SD_LOWERING_ROOTS").add(ROOT);
        tree.list("SD_LOWERING_GLOB_DIRS_RECURSIVE").add("include/mlir/passes");
        tree.list("SD_LOWERING_GLOB_DIRS_FLAT").add("include/types");
        tree.list("SD_LOWERING_EXTENSIONS").addAll(List.of("h", "hpp", "hXX", "cpp"));
        tree.list(FILES).addAll(List.of(PINS, PATCH, GENERATOR, CONFIG_IN, ROOT, HELPER, HASHED));
        tree.list("SD_LOWERING_INCLUDE_ROOTS").addAll(List.of("include", "include/graph"));
        tree.list("SD_LOWERING_EXTERNAL_PREFIXES").addAll(List.of("mlir/", "llvm/", "vulkan/"));
        tree.list("SD_LOWERING_VENDORED_PREFIXES").add("flatbuffers/");
        tree.list("SD_LOWERING_TYPE_MACRO_SOURCES")
                .addAll(List.of("cmake/PostBuild.cmake", "cmake/TypeValidation.cmake"));
        tree.list(ALLOWLIST);
        tree.list("SD_LOWERING_GENERATED_HEADERS")
                .addAll(List.of("vulkan_lowering_abi.h", "config.h", "system/selective_rendering.h"));
        tree.list("SD_LOWERING_CONSTANT_GATES").addAll(List.of("HAVE_VULKAN", "HAVE_MLIR"));
        tree.list("SD_LOWERING_VALUE_HASHED_NAMES")
                .addAll(List.of("SD_SELECTIVE_TYPES", "DEFAULT_ENGINE", "HAVE_CUTLASS"));
        tree.list("SD_LOWERING_GENERATOR_SCRIPTS").add(GENERATOR);
        tree.list("SD_LOWERING_RECORDED_CMAKE_VARIABLES").addAll(List.of(
                "SD_TYPES_LIST", "SD_TYPE_PROFILE", "SD_ENABLE_SEMANTIC_FILTERING", "SD_SELECTIVE_TYPES"));
        tree.list(MESSAGE_ONLY);
        tree.list(EXTERNAL_HAS);
        tree.list("SD_LOWERING_VARIABLE_GATE").add("HAVE_LEVELZERO");
        tree.list("SD_LOWERING_VARIABLE_GATE_FORM").add(CANONICAL);
        return tree;
    }

    /** A {@code <tmp>/libnd4j} tree: file texts by relative path, plus the data-file variables as lists. */
    private static final class Fixture {
        private final Path libnd4j;
        private final Map<String, String> files = new LinkedHashMap<>();
        private final Map<String, List<String>> data = new LinkedHashMap<>();

        Fixture(Path parent) {
            this.libnd4j = parent.resolve("libnd4j");
        }

        Fixture put(String relative, String content) {
            files.put(relative, content);
            return this;
        }

        String get(String relative) {
            return files.get(relative);
        }

        Fixture append(String relative, String text) {
            return put(relative, get(relative) + text);
        }

        /** Removes the file from the tree (and from disk if it was already written); the data file keeps its entry. */
        Fixture drop(String relative) throws IOException {
            files.remove(relative);
            Files.deleteIfExists(libnd4j.resolve(relative));
            return this;
        }

        /** The mutable item list of one SD_LOWERING_* variable of the data file. */
        List<String> list(String variable) {
            return data.computeIfAbsent(variable, key -> new ArrayList<>());
        }

        Path dataFile() {
            return libnd4j.resolve("cmake/VulkanLoweringSources.cmake");
        }

        Fixture write() throws IOException {
            for (Map.Entry<String, String> file : files.entrySet()) {
                store(libnd4j.resolve(file.getKey()), file.getValue());
            }
            store(dataFile(), render());
            return this;
        }

        private String render() {
            StringBuilder text = new StringBuilder("# Fixture data file in the SD_LOWERING_* schema.\n");
            for (Map.Entry<String, List<String>> variable : data.entrySet()) {
                text.append("set(").append(variable.getKey());
                if (variable.getValue().isEmpty()) {
                    text.append(" \"\"");
                }
                for (String item : variable.getValue()) {
                    text.append("\n    \"").append(item).append('"');
                }
                text.append(")\n");
            }
            return text.toString();
        }
    }

    private static final class Result {
        private final int code;
        private final String output;

        private Result(int code, String output) {
            this.code = code;
            this.output = output;
        }

        String flat() {
            return output.replaceAll("\\s+", " ");
        }
    }
}
