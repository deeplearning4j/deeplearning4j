/*
 * Copyright (c) Eclipse Deeplearning4j
 * SPDX-License-Identifier: Apache-2.0
 */
package org.eclipse.deeplearning4j.nd4j.libnd4j;

import org.junit.jupiter.api.Named;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.common.tests.tags.TagNames;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

import java.io.File;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.Locale;
import java.util.Set;
import java.util.TreeSet;
import java.util.concurrent.TimeUnit;
import java.util.regex.Matcher;
import java.util.regex.Pattern;
import java.util.stream.Collectors;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assertions.fail;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * Runs the libnd4j CMake script contracts ({@code libnd4j/cmake/tests/*ContractTest.cmake}) as
 * {@code cmake -P <script>} subprocesses and asserts the exit code and the script's success marker.
 *
 * <p>These scripts are registered with {@code add_test} in {@code libnd4j/CMakeLists.txt}, but only
 * under {@code SD_BUILD_TESTS} and nothing invokes {@code ctest}, so before this class nothing
 * executed them. This class, not the {@code add_test} entries, is their execution path. Each case
 * passes exactly the {@code -D} arguments its {@code add_test} entry passes.
 *
 * <p>Tool resolution (no silent skip: a missing tool fails the case with the property to set):
 * <ul>
 *   <li>cmake: {@code -Dorg.nd4j.cmake.path}, else {@code CMAKE_COMMAND} recorded in
 *   {@code libnd4j/blasbuild/<chip>/CMakeCache.txt}, else {@code cmake} on PATH;</li>
 *   <li>C++ compiler / readelf: {@code -Dorg.nd4j.cmake.contract.cxx} / {@code .readelf}, else
 *   {@code CMAKE_CXX_COMPILER} / {@code CMAKE_READELF} from the same cache, else PATH;</li>
 *   <li>patchelf (the patchelf contracts only) resolves through the PINNED PRODUCTION path,
 *   never PATH, never a host install: {@code -Dorg.nd4j.cmake.contract.patchelf}, then the
 *   {@code DL4J_ZLUDA_PATCHELF} environment variable, then the pinned, SHA256-verified download
 *   under {@code platform-tests/target/cmake-contract-deps}. All three are done by one
 *   {@code cmake -P libnd4j/cmake/ResolvePatchelf.cmake}, which includes the same
 *   {@code PatchelfResolution.cmake} that production's {@code resolve_zluda_host_tools}
 *   ({@code ZludaConfiguration.cmake}) calls, so the order, version, URL, hash and version check
 *   exist once. A download or version-check failure fails the case loudly.</li>
 * </ul>
 *
 * <p>Run one case: {@code -Dtest=CmakeScriptContractTest -Dtest.cases.match=^zluda_windows}.
 * Backend independent (no Nd4j backend is loaded, hence {@code TagNames.BACKEND_FREE}); untagged by
 * smoke/backend groups, so group-filtered profiles ({@code -Psmoke}, {@code test-zluda}, ...) do not
 * select it.
 */
@Tag("cmake-contract")
@Tag(TagNames.BACKEND_FREE)
class CmakeScriptContractTest {
    private static final Logger log = LoggerFactory.getLogger(CmakeScriptContractTest.class);

    static final String CXX_PROPERTY = "org.nd4j.cmake.contract.cxx";
    static final String READELF_PROPERTY = "org.nd4j.cmake.contract.readelf";
    static final String PATCHELF_PROPERTY = "org.nd4j.cmake.contract.patchelf";
    static final String PATCHELF_ENVIRONMENT = "DL4J_ZLUDA_PATCHELF";
    private static final String PATCHELF_MARKER = "DL4J_PATCHELF_RESOLVED=";
    private static final long SCRIPT_TIMEOUT_SECONDS = 900;
    private static final long RESOLVE_TIMEOUT_SECONDS = 900;
    private static final String LIBND4J_SOURCE_DIR = "LIBND4J_SOURCE_DIR";
    private static final String SDX_SOURCE_DIR = "SDX_SOURCE_DIR";

    /**
     * One script and the exact inputs its add_test entry supplies. platform-tests compiles at Java 11
     * (maven.compiler.source/target), so this is a plain value class with record-style accessors.
     */
    private static final class Contract {
        private final String id;
        private final String script;
        private final String sourceDirVariable;
        private final boolean linuxOnly;
        private final boolean needsBinaryDir;
        private final boolean needsToolchain;
        private final boolean needsPatchelf;
        private final List<String> markers;
        private final List<String> forbidden;

        Contract(String id, String script, String sourceDirVariable, boolean linuxOnly, boolean needsBinaryDir,
                 boolean needsToolchain, boolean needsPatchelf, List<String> markers, List<String> forbidden) {
            this.id = id;
            this.script = script;
            this.sourceDirVariable = sourceDirVariable;
            this.linuxOnly = linuxOnly;
            this.needsBinaryDir = needsBinaryDir;
            this.needsToolchain = needsToolchain;
            this.needsPatchelf = needsPatchelf;
            this.markers = markers;
            this.forbidden = forbidden;
        }

        String id() { return id; }
        String script() { return script; }
        String sourceDirVariable() { return sourceDirVariable; }
        boolean linuxOnly() { return linuxOnly; }
        boolean needsBinaryDir() { return needsBinaryDir; }
        boolean needsToolchain() { return needsToolchain; }
        boolean needsPatchelf() { return needsPatchelf; }
        List<String> markers() { return markers; }
        List<String> forbidden() { return forbidden; }

        @Override
        public String toString() { return id; }
    }

    private static final class Result {
        private final int exitCode;
        private final String output;

        Result(int exitCode, String output) {
            this.exitCode = exitCode;
            this.output = output;
        }

        int exitCode() { return exitCode; }
        String output() { return output; }
    }

    private static final List<Contract> CONTRACTS = List.of(
            // Orphaned generated chunk pruning. Args: LIBND4J_SOURCE_DIR, TEST_BINARY_DIR.
            new Contract("generated_chunk_pruning_contract", "GeneratedChunkPruningContractTest.cmake",
                    LIBND4J_SOURCE_DIR, false, true, false, false,
                    List.of("Generated chunk pruning contract passed"), List.of()),
            // add_test zluda_windows_runtime_contract: LIBND4J_SOURCE_DIR only; writes below the cwd
            // (CMAKE_CURRENT_BINARY_DIR in -P mode), which is the per-case temp dir.
            new Contract("zluda_windows_runtime_contract", "ZludaWindowsRuntimeContractTest.cmake",
                    LIBND4J_SOURCE_DIR, false, false, false, false,
                    List.of("ZLUDA runtime contract passed"), List.of()),
            // add_test shared_runtime_alias_contract: all five arguments. Linux-only here because the
            // fixtures are ELF DSOs checked with readelf and edited with patchelf (the zluda-amd ELF block of
            // StageSharedRuntime.cmake). The CMake registration is NOT keyed on the OS: it is registered
            // whenever dl4j_patchelf_contracts_registered finds a patchelf source (explicit,
            // DL4J_ZLUDA_PATCHELF, or the pinned asset on a Linux x86_64 build host). The script has no skip
            // path any more.
            new Contract("shared_runtime_alias_contract", "SharedRuntimeAliasContractTest.cmake",
                    LIBND4J_SOURCE_DIR, true, true, true, true,
                    List.of("Shared-runtime aliases, no-SONAME DSOs, primary-root managed closure, "
                            + "and classifier package are preserved"),
                    List.of("patchelf is unavailable")),
            // add_test sdx_zluda_patchelf_contract (R5): the standalone SDX target of a Linux ZLUDA build
            // is staged with the patchelf setup_zluda() resolved. Same five arguments as the alias contract.
            new Contract("sdx_zluda_patchelf_contract", "SdxZludaPatchelfContractTest.cmake",
                    LIBND4J_SOURCE_DIR, true, true, true, true,
                    List.of("SDX ZLUDA patchelf contract passed"), List.of()),
            // add_test patchelf_source_selection_contract (R4): the explicit / environment / pinned
            // decision per build host (x86_64 Linux, aarch64 Linux with and without an explicit patchelf,
            // non-Linux). Needs no tool: a shell stub stands in for patchelf, the host is named by the script.
            new Contract("patchelf_source_selection_contract", "PatchelfSourceSelectionContractTest.cmake",
                    LIBND4J_SOURCE_DIR, true, true, false, false,
                    List.of("patchelf source-selection contract passed"), List.of()),
            // add_test rocm_kpack_runtime_contract: LIBND4J_SOURCE_DIR, TEST_BINARY_DIR, compiler, readelf.
            new Contract("rocm_kpack_runtime_contract", "RocmKpackRuntimeContractTest.cmake",
                    LIBND4J_SOURCE_DIR, true, true, true, false,
                    List.of("ROCm kpack runtime contract passed"), List.of()),
            // add_test cublas_lazy_solver_contract: LIBND4J_SOURCE_DIR only (reads sources, incl. the
            // CudaZeroHandler.java next to libnd4j).
            new Contract("cublas_lazy_solver_contract", "CublasLazySolverContractTest.cmake",
                    LIBND4J_SOURCE_DIR, false, false, false, false,
                    List.of("cuSolver lazy-handle contract passed"), List.of()),
            // Not registered with add_test at all today. LIBND4J_SOURCE_DIR; TEST_BINARY_DIR is passed
            // so the child configure does not write into libnd4j/blasbuild (the script's default).
            new Contract("external_project_compatibility_contract",
                    "ExternalProjectCompatibilityContractTest.cmake",
                    LIBND4J_SOURCE_DIR, false, true, false, false,
                    List.of("ExternalProject compatibility contract passed with CMake"), List.of()),
            // Not registered with add_test at all today. SDX_SOURCE_DIR is the libnd4j directory.
            new Contract("sdx_feature_auto_selection_contract",
                    "SdxFeatureAutoSelectionContractTest.cmake",
                    SDX_SOURCE_DIR, false, false, false, false,
                    List.of("SDX feature auto-selection contract passed"), List.of()),
            // PartialLinking.cmake links the OBJECT library's explicit object list only.
            new Contract("partial_linking_object_list_contract", "PartialLinkingObjectListContractTest.cmake",
                    LIBND4J_SOURCE_DIR, true, true, true, false,
                    List.of("Partial linking links only the object library's own objects"), List.of()),
            // SdxRuntimePackage.cmake preserves the staged runtime manifest's loader names.
            new Contract("sdx_staged_runtime_package_contract", "SdxStagedRuntimePackageContractTest.cmake",
                    LIBND4J_SOURCE_DIR, false, true, false, false,
                    List.of("SDX staged runtime package contract passed"), List.of()));

    /** The pinned patchelf is resolved once per JVM; the resolver output is kept for failure messages. */
    private static Path resolvedPatchelf;

    @TempDir
    Path temp;

    static Stream<Arguments> contracts() {
        return CONTRACTS.stream().map(contract -> Arguments.of(Named.of(contract.id(), contract)));
    }

    @ParameterizedTest(name = "{0}")
    @MethodSource("contracts")
    void scriptContractHolds(Contract contract) throws Exception {
        assumeTrue(!contract.linuxOnly() || isLinux(),
                contract.id() + " is Linux-only; host is " + System.getProperty("os.name"));
        Path libnd4j = libnd4jHome();
        Path script = libnd4j.resolve("cmake").resolve("tests").resolve(contract.script());
        assertTrue(Files.isRegularFile(script), "Contract script is missing: " + script);

        List<String> command = new ArrayList<>();
        command.add(resolveCmake(libnd4j).toString());
        command.add("-D" + contract.sourceDirVariable() + "=" + libnd4j);
        if (contract.needsBinaryDir()) {
            Path workDir = Files.createDirectories(temp.resolve("work"));
            command.add("-DTEST_BINARY_DIR=" + workDir);
        }
        if (contract.needsToolchain()) {
            command.add("-DTEST_CXX_COMPILER=" + resolveTool(libnd4j, "C++ compiler", CXX_PROPERTY,
                    "CMAKE_CXX_COMPILER", "c++", "g++", "clang++"));
            command.add("-DTEST_READELF=" + resolveTool(libnd4j, "readelf", READELF_PROPERTY,
                    "CMAKE_READELF", "readelf", "llvm-readelf"));
        }
        if (contract.needsPatchelf()) {
            command.add("-DTEST_PATCHELF=" + resolvePatchelf(libnd4j));
        }
        command.add("-P");
        command.add(script.toString());

        Result result = run(command);
        assertEquals(0, result.exitCode(),
                contract.id() + " failed; command: " + String.join(" ", command) + "\n" + result.output());
        for (String marker : contract.markers()) {
            assertTrue(result.output().contains(marker),
                    contract.id() + " exited 0 without its success marker '" + marker
                            + "' (an early return would look the same):\n" + result.output());
        }
        for (String forbidden : contract.forbidden()) {
            assertFalse(result.output().contains(forbidden),
                    contract.id() + " silently skipped part of its contract ('" + forbidden + "'):\n"
                            + result.output());
        }
    }

    /** A new *ContractTest.cmake dropped into libnd4j/cmake/tests must get a case, not rot unexecuted. */
    @Test
    void everyContractScriptHasACase() throws IOException {
        Path directory = libnd4jHome().resolve("cmake").resolve("tests");
        Set<String> onDisk;
        try (Stream<Path> files = Files.list(directory)) {
            onDisk = files.map(path -> path.getFileName().toString())
                    .filter(name -> name.endsWith("ContractTest.cmake"))
                    .collect(Collectors.toCollection(TreeSet::new));
        }
        Set<String> covered = CONTRACTS.stream().map(Contract::script)
                .collect(Collectors.toCollection(TreeSet::new));
        assertEquals(covered, onDisk,
                "libnd4j/cmake/tests/*ContractTest.cmake and CONTRACTS differ; add a case for every script");
    }

    /**
     * The patchelf pin (upstream URL and SHA256) and the version pattern exist in exactly one file,
     * and the shared resolution never consults PATH or a find_program() cache entry.
     */
    @Test
    void patchelfPinAndResolutionHaveOneDefinitionAndNeverUsePath() throws IOException {
        Path cmakeDirectory = libnd4jHome().resolve("cmake");
        Path resolution = cmakeDirectory.resolve("PatchelfResolution.cmake");
        assertTrue(Files.isRegularFile(resolution), "Missing shared patchelf resolution: " + resolution);
        String resolutionText = Files.readString(resolution, StandardCharsets.UTF_8);

        Matcher pin = Pattern.compile("set\\(_patchelf_sha256 \"([0-9a-f]{64})\"\\)").matcher(resolutionText);
        assertTrue(pin.find(), "PatchelfResolution.cmake does not pin a SHA256");
        String sha256 = pin.group(1);

        List<Path> cmakeFiles = new ArrayList<>();
        try (Stream<Path> files = Files.walk(libnd4jHome(), 3)) {
            files.filter(path -> {
                        String name = path.getFileName().toString();
                        return name.endsWith(".cmake") || name.equals("CMakeLists.txt");
                    })
                    .filter(path -> !libnd4jHome().relativize(path).startsWith("blasbuild"))
                    .forEach(cmakeFiles::add);
        }
        int shaDefinitions = 0;
        int urlDefinitions = 0;
        int versionPatternDefinitions = 0;
        int environmentReads = 0;
        for (Path file : cmakeFiles) {
            String text = Files.readString(file, StandardCharsets.UTF_8);
            shaDefinitions += occurrences(text, sha256);
            urlDefinitions += occurrences(text, "NixOS/patchelf");
            versionPatternDefinitions += occurrences(text, "^patchelf [0-9]");
            environmentReads += occurrences(text, "$ENV{" + PATCHELF_ENVIRONMENT + "}");
        }
        assertEquals(1, shaDefinitions, "the patchelf SHA256 must occur exactly once below libnd4j");
        assertEquals(1, urlDefinitions, "the patchelf upstream URL must occur exactly once below libnd4j");
        assertEquals(1, versionPatternDefinitions,
                "the '^patchelf [0-9]' version pattern must occur exactly once below libnd4j");
        // The resolution ORDER (explicit, environment variable, pinned download) is one definition too:
        // the environment variable is read once, inside dl4j_patchelf_select_source, which production
        // (resolve_zluda_host_tools), the CMake test registration and this harness all reach.
        assertEquals(1, environmentReads,
                "$ENV{" + PATCHELF_ENVIRONMENT + "} must be read exactly once below libnd4j");
        assertTrue(resolutionText.contains("$ENV{" + PATCHELF_ENVIRONMENT + "}"),
                "the one environment read must be in PatchelfResolution.cmake");
        // The pinned asset is a Linux x86_64 binary: the build-host predicate for it is written once.
        assertEquals(1, occurrences(resolutionText, "^(x86_64|amd64|AMD64)$"),
                "the pinned-host CPU expression must occur exactly once in PatchelfResolution.cmake");
        assertEquals(1, occurrences(resolutionText, "function(dl4j_patchelf_pinned_host"),
                "dl4j_patchelf_pinned_host must be defined exactly once");
        assertFalse(resolutionText.contains("UNIX AND NOT APPLE"),
                "PatchelfResolution.cmake answers the build-host question; the ELF-target question "
                        + "(UNIX AND NOT APPLE) is asked where packaging edits ELF, not here");
        String zluda = Files.readString(cmakeDirectory.resolve("ZludaConfiguration.cmake"),
                StandardCharsets.UTF_8);
        assertTrue(zluda.contains("dl4j_resolve_patchelf("),
                "resolve_zluda_host_tools must call dl4j_resolve_patchelf, not restate the order");
        assertFalse(zluda.contains("dl4j_patchelf_download"),
                "ZludaConfiguration.cmake must not call the download directly");

        for (Path file : List.of(resolution, cmakeDirectory.resolve("ResolvePatchelf.cmake"))) {
            String text = Files.readString(file, StandardCharsets.UTF_8);
            assertFalse(text.contains("find_program"), file + " must not use find_program()");
            assertFalse(text.contains("$ENV{PATH}"), file + " must not read PATH");
        }
    }

    /**
     * The patchelf contracts (shared_runtime_alias_contract, sdx_zluda_patchelf_contract) are registered under
     * the resolver's own decision, {@code dl4j_patchelf_contracts_registered}, which asks
     * {@code dl4j_patchelf_select_source}: explicit, then DL4J_ZLUDA_PATCHELF, then the pinned asset, which
     * exists for Linux x86_64 build hosts only and whose host predicate ({@code dl4j_patchelf_pinned_host}) is
     * the same one the download's host check calls. Linux x86_64 registers; Linux aarch64 registers only with
     * an explicit patchelf, and otherwise does not register and does not fail the configure (the executed rows
     * are in PatchelfSourceSelectionContractTest.cmake).
     *
     * <p>Whether the packaging of a given TARGET edits ELF files (and so requires patchelf) is a
     * different question, answered once by {@code dl4j_elf_packaging_host()} (ElfPackagingHost.cmake).
     * R6: StageSharedRuntime.cmake's zluda-amd block and CudaConfiguration.cmake's patchelf
     * requirement both call it instead of restating {@code UNIX AND NOT APPLE}; neither may call
     * the pinned-host predicate or any patchelf resolver function.
     */
    @Test
    void patchelfContractsAreRegisteredUnderTheResolversDecision() throws IOException {
        Path cmakeDirectory = libnd4jHome().resolve("cmake");
        String resolution = Files.readString(cmakeDirectory.resolve("PatchelfResolution.cmake"),
                StandardCharsets.UTF_8);
        assertFalse(resolution.contains("dl4j_patchelf_packaging_host"),
                "the packaging-host function conflated the build-host and ELF-target questions and is gone");
        String hostFunction = functionBody(resolution, "dl4j_patchelf_pinned_host");
        assertTrue(hostFunction.contains("\"${_patchelf_host_os}\"")
                        || hostFunction.contains("_patchelf_host_os STREQUAL \"Linux\""),
                "the pinned-host predicate is defined here");
        String download = functionBody(resolution, "dl4j_patchelf_download");
        assertTrue(download.contains("dl4j_patchelf_pinned_host("),
                "the pinned download's host check must call the shared predicate");
        assertFalse(download.contains("CMAKE_HOST_SYSTEM"),
                "the pinned download must not restate the host expression");
        String selector = functionBody(resolution, "dl4j_patchelf_select_source");
        assertTrue(selector.contains("dl4j_patchelf_pinned_host("),
                "the registration decision must reach the same predicate");
        assertFalse(selector.contains("CMAKE_HOST_SYSTEM"), "the selector must not restate the host expression");
        int explicit = selector.indexOf("\"${_select_EXPLICIT}\"");
        int environment = selector.indexOf("elseif(NOT \"${_env_patchelf}\"");
        int pinned = selector.indexOf("dl4j_patchelf_pinned_host(_pinned_host");
        assertTrue(explicit >= 0 && explicit < environment && environment < pinned,
                "the order is explicit, then the environment variable, then the pinned asset");

        // The ELF-target question is NOT the pinned-host question: both packaging consumers
        // answer it through dl4j_elf_packaging_host() (R6), which this file defines once.
        String elfHost = Files.readString(cmakeDirectory.resolve("ElfPackagingHost.cmake"),
                StandardCharsets.UTF_8);
        assertTrue(elfHost.contains("function(dl4j_elf_packaging_host"),
                "dl4j_elf_packaging_host must be defined, in ElfPackagingHost.cmake");
        assertEquals(1, occurrences(elfHost, "UNIX AND NOT APPLE"),
                "the ELF-target expression is written once, inside dl4j_elf_packaging_host");
        assertFalse(elfHost.contains("dl4j_patchelf_"),
                "ElfPackagingHost.cmake must not call the patchelf resolver functions");
        String stage = Files.readString(cmakeDirectory.resolve("StageSharedRuntime.cmake"), StandardCharsets.UTF_8);
        int stageElf = stage.indexOf("dl4j_elf_packaging_host(_zluda_elf_packaging_host)");
        int stageBlock = stage.indexOf("RUNTIME_POLICY STREQUAL \"zluda-amd\"");
        assertTrue(stageElf >= 0 && stageBlock >= 0 && stageBlock < stageElf,
                "the zluda-amd ELF block gates on dl4j_elf_packaging_host (R6)");
        assertFalse(stage.contains("dl4j_patchelf_"), "StageSharedRuntime.cmake must not call the resolver functions");
        String cuda = Files.readString(cmakeDirectory.resolve("CudaConfiguration.cmake"), StandardCharsets.UTF_8);
        assertFalse(cuda.contains("dl4j_patchelf_"), "CudaConfiguration.cmake must not call the resolver functions");
        int cudaElf = cuda.indexOf("dl4j_elf_packaging_host(_cuda_elf_packaging_host)");
        int cudaRequirement = cuda.indexOf("set(_cuda_patchelf_executable \"${ZLUDA_PATCHELF}\")");
        assertTrue(cudaElf >= 0 && cudaElf < cudaRequirement,
                "the patchelf requirement stays under dl4j_elf_packaging_host in CudaConfiguration.cmake (R6)");

        // The registration branch: macOS/Windows + an explicit patchelf + SD_BUILD_TESTS=ON registers
        // nothing and fails nothing (reason not-elf-host, executed in PatchelfSourceSelectionContractTest.cmake);
        // this pins that both patchelf contracts sit inside the one registered branch.
        String lists = Files.readString(libnd4jHome().resolve("CMakeLists.txt"), StandardCharsets.UTF_8);
        int selection = lists.indexOf("dl4j_patchelf_contracts_registered(SD_TEST_PATCHELF_CONTRACTS");
        int registration = lists.indexOf("NAME shared_runtime_alias_contract");
        int sdxRegistration = lists.indexOf("NAME sdx_zluda_patchelf_contract");
        int otherBranch = registration < 0 ? -1 : lists.indexOf("else()", registration);
        assertTrue(selection >= 0 && selection < registration && registration < sdxRegistration
                        && sdxRegistration < otherBranch,
                "the registration decision must precede both patchelf registrations inside one branch");
        String between = lists.substring(selection, registration);
        assertTrue(between.contains("if(SD_TEST_PATCHELF_CONTRACTS)"),
                "the registrations must sit inside if(SD_TEST_PATCHELF_CONTRACTS)");
        for (String forbidden : List.of("find_program", "UNIX AND NOT APPLE", "CMAKE_HOST_SYSTEM")) {
            assertFalse(between.contains(forbidden),
                    "the registration must not restate a host expression or search PATH: " + forbidden);
        }
        assertFalse(lists.substring(selection, otherBranch).contains("FATAL_ERROR"),
                "an unsupported host with no patchelf must skip the registration, not fail the configure");
    }

    /**
     * R5: every producer of the zluda-amd runtime policy forwards the patchelf setup_zluda() resolved. nd4jcuda
     * ({@code configure_cuda_linking}) always did; the standalone SDX target ({@code configure_sdx_triton_linking})
     * did not, so StageSharedRuntime.cmake's ELF block reached its patchelf FATAL on Linux. The behavioural proof
     * is SdxZludaPatchelfContractTest.cmake; this pins the structure and the one-resolution rule.
     */
    @Test
    void everyZludaAmdStagingProducerPassesTheResolvedPatchelf() throws IOException {
        Path cmakeDirectory = libnd4jHome().resolve("cmake");
        String policy = "-DRUNTIME_POLICY=$<IF:$<BOOL:${SD_ZLUDA}>,zluda-amd,default>";
        Set<String> producers = new TreeSet<>();
        try (Stream<Path> files = Files.list(cmakeDirectory)) {
            for (Path file : files.filter(path -> path.getFileName().toString().endsWith(".cmake"))
                    .collect(Collectors.toList())) {
                if (Files.readString(file, StandardCharsets.UTF_8).contains("-DRUNTIME_POLICY=")) {
                    producers.add(file.getFileName().toString());
                }
            }
        }
        assertEquals(new TreeSet<>(List.of("BuildSDX.cmake", "CudaConfiguration.cmake")), producers,
                "a new producer of the zluda-amd policy must forward the resolved patchelf and join this test");
        for (String[] producer : new String[][] {
                {"CudaConfiguration.cmake", "_cuda_patchelf_executable"},
                {"BuildSDX.cmake", "_sdx_patchelf_executable"}}) {
            String text = Files.readString(cmakeDirectory.resolve(producer[0]), StandardCharsets.UTF_8);
            int at = text.indexOf(policy);
            assertTrue(at >= 0, producer[0] + " selects the zluda-amd policy");
            int start = text.lastIndexOf("add_custom_command(TARGET", at);
            int end = text.indexOf("VERBATIM)", at);
            assertTrue(start >= 0 && end > at, producer[0] + " stages in a POST_BUILD custom command");
            String command = text.substring(start, end);
            assertTrue(command.contains("\"-DPATCHELF_EXECUTABLE=${" + producer[1] + "}\""),
                    producer[0] + " must pass -DPATCHELF_EXECUTABLE to StageSharedRuntime.cmake");
            assertTrue(command.contains("StageSharedRuntime.cmake"), producer[0] + " stages through StageSharedRuntime");
        }
        String sdx = Files.readString(cmakeDirectory.resolve("BuildSDX.cmake"), StandardCharsets.UTF_8);
        assertTrue(sdx.contains("set(_sdx_patchelf_executable \"${ZLUDA_PATCHELF}\")"),
                "the SDX path forwards the value setup_zluda() left in ZLUDA_PATCHELF");
        assertFalse(sdx.contains("dl4j_resolve_patchelf(")
                        || Pattern.compile("find_program\\([^)]*patchelf", Pattern.CASE_INSENSITIVE).matcher(sdx).find(),
                "BuildSDX.cmake must not resolve patchelf a second time");
    }

    private static String functionBody(String text, String name) {
        int start = text.indexOf("function(" + name);
        assertTrue(start >= 0, "PatchelfResolution.cmake must define " + name);
        return text.substring(start, text.indexOf("endfunction()", start));
    }

    private static int occurrences(String text, String needle) {
        int count = 0;
        int index = text.indexOf(needle);
        while (index >= 0) {
            count++;
            index = text.indexOf(needle, index + needle.length());
        }
        return count;
    }

    private static boolean isLinux() {
        return System.getProperty("os.name", "").toLowerCase(Locale.ROOT).contains("linux");
    }

    private static Path libnd4jHome() {
        Path home = Libnd4jTestHelper.getLibnd4jHome();
        assertNotNull(home, "libnd4j home not found; set -D" + Libnd4jTestHelper.LIBND4J_HOME_PROPERTY
                + " or LIBND4J_HOME");
        Path normalized = home.toAbsolutePath().normalize();
        assertTrue(Files.isDirectory(normalized.resolve("cmake").resolve("tests")),
                "No cmake/tests directory below libnd4j home " + normalized);
        return normalized;
    }

    private Result run(List<String> command) throws Exception {
        Path logs = Files.createDirectories(temp.resolve("logs"));
        Path output = Files.createTempFile(logs, "cmake-contract-", ".log");
        return runIn(command, temp, output, SCRIPT_TIMEOUT_SECONDS);
    }

    private static Result runIn(List<String> command, Path workingDirectory, Path output, long timeoutSeconds)
            throws Exception {
        Process process = new ProcessBuilder(command)
                .directory(workingDirectory.toFile())
                .redirectErrorStream(true)
                .redirectOutput(output.toFile())
                .start();
        if (!process.waitFor(timeoutSeconds, TimeUnit.SECONDS)) {
            process.destroyForcibly();
            fail("cmake -P exceeded " + timeoutSeconds + "s: " + String.join(" ", command));
        }
        return new Result(process.exitValue(),
                new String(Files.readAllBytes(output), StandardCharsets.UTF_8));
    }

    private static Path resolveCmake(Path libnd4j) throws IOException {
        return resolveTool(libnd4j, "cmake", NativeBuildHelper.CMAKE_PATH_PROPERTY, "CMAKE_COMMAND", "cmake");
    }

    /**
     * patchelf through the pinned production path: {@code -D<PATCHELF_PROPERTY>}, then
     * {@code $DL4J_ZLUDA_PATCHELF}, then the pinned download below {@code platform-tests/target}.
     * The three-way order, the SHA256-verified download and the version check are
     * {@code libnd4j/cmake/PatchelfResolution.cmake}, run via {@code ResolvePatchelf.cmake}. PATH is never
     * consulted. Any failure (a set-but-wrong value, a failed download, a failed hash or version check)
     * fails the calling case with the resolver output.
     */
    private static synchronized Path resolvePatchelf(Path libnd4j) throws Exception {
        if (resolvedPatchelf != null) {
            return resolvedPatchelf;
        }
        String explicit = System.getProperty(PATCHELF_PROPERTY, "");
        String environment = System.getenv(PATCHELF_ENVIRONMENT);
        log.info("patchelf resolution: -D{}={}, ${}={}, pinned download below platform-tests/target/cmake-contract-deps "
                        + "(PATH is never consulted)", PATCHELF_PROPERTY, explicit.isEmpty() ? "<unset>" : explicit,
                PATCHELF_ENVIRONMENT, environment == null || environment.isEmpty() ? "<unset>" : environment);

        Path dependencyRoot = Path.of(System.getProperty("user.dir"), "target", "cmake-contract-deps")
                .toAbsolutePath().normalize();
        Files.createDirectories(dependencyRoot);
        Path entry = libnd4j.resolve("cmake").resolve("ResolvePatchelf.cmake");
        assertTrue(Files.isRegularFile(entry), "Missing patchelf resolver entry script: " + entry);

        List<String> command = new ArrayList<>();
        command.add(resolveCmake(libnd4j).toString());
        command.add("-DPATCHELF_DEPENDENCY_ROOT=" + dependencyRoot);
        if (!explicit.isEmpty()) {
            command.add("-DPATCHELF_EXPLICIT=" + explicit);
        }
        command.add("-P");
        command.add(entry.toString());

        Path output = Files.createTempFile(dependencyRoot, "resolve-patchelf-", ".log");
        Result result = runIn(command, dependencyRoot, output, RESOLVE_TIMEOUT_SECONDS);
        log.info("patchelf resolver output:\n{}", result.output());
        if (result.exitCode() != 0) {
            return fail("The pinned patchelf could not be resolved (exit " + result.exitCode()
                    + "). Provide -D" + PATCHELF_PROPERTY + "=<absolute path> or " + PATCHELF_ENVIRONMENT
                    + ", or allow the pinned download. Command: " + String.join(" ", command) + "\n"
                    + result.output());
        }
        Matcher marker = Pattern.compile(Pattern.quote(PATCHELF_MARKER) + "(\\S.*)$", Pattern.MULTILINE)
                .matcher(result.output());
        if (!marker.find()) {
            return fail("The patchelf resolver exited 0 without printing " + PATCHELF_MARKER + "<path>:\n"
                    + result.output());
        }
        Path patchelf = Path.of(marker.group(1).trim());
        if (!Files.isRegularFile(patchelf) || !Files.isExecutable(patchelf)) {
            return fail("The resolved patchelf is not an executable file: " + patchelf + "\n"
                    + result.output());
        }
        resolvedPatchelf = patchelf;
        return patchelf;
    }

    /** property override, then the value the libnd4j build recorded in its CMakeCache.txt, then PATH. */
    private static Path resolveTool(Path libnd4j, String label, String property, String cacheKey,
                                    String... pathNames) throws IOException {
        String configured = System.getProperty(property);
        if (configured != null && !configured.isEmpty()) {
            return requireExecutable(Path.of(configured), label, "-D" + property);
        }
        if (cacheKey != null) {
            String recorded = cacheValue(libnd4j, cacheKey);
            if (recorded != null) {
                return requireExecutable(Path.of(recorded), label, cacheKey + " recorded in the libnd4j build cache");
            }
        }
        for (String name : pathNames) {
            Path found = onPath(name);
            if (found != null) {
                return found;
            }
        }
        return fail(label + " not found: tried " + (cacheKey == null ? "" : cacheKey + " in "
                + libnd4j.resolve("blasbuild").resolve(Libnd4jTestHelper.getChip()).resolve("CMakeCache.txt")
                + ", ") + "PATH for " + String.join(", ", pathNames) + ". Install it or pass -D" + property
                + "=<absolute path>.");
    }

    private static Path requireExecutable(Path path, String label, String source) {
        if (!Files.isRegularFile(path) || !Files.isExecutable(path)) {
            return fail(label + " from " + source + " is not an executable file: " + path);
        }
        return path;
    }

    private static Path onPath(String name) {
        String path = System.getenv("PATH");
        if (path == null) {
            return null;
        }
        for (String directory : path.split(File.pathSeparator)) {
            if (directory.isEmpty()) {
                continue;
            }
            Path candidate = Path.of(directory).resolve(name);
            if (Files.isRegularFile(candidate) && Files.isExecutable(candidate)) {
                return candidate;
            }
        }
        return null;
    }

    private static String cacheValue(Path libnd4j, String key) throws IOException {
        Path cache = libnd4j.resolve("blasbuild").resolve(Libnd4jTestHelper.getChip()).resolve("CMakeCache.txt");
        if (!Files.isRegularFile(cache)) {
            return null;
        }
        Pattern entry = Pattern.compile("^" + Pattern.quote(key) + ":[A-Za-z]+=(.+)$");
        for (String line : new String(Files.readAllBytes(cache), StandardCharsets.UTF_8).split("\\R")) {
            Matcher matcher = entry.matcher(line);
            if (matcher.matches() && !matcher.group(1).endsWith("-NOTFOUND")) {
                return matcher.group(1);
            }
        }
        return null;
    }
}
