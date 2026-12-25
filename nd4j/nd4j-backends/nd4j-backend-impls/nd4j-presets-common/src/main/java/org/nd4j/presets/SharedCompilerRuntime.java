/*
 * ******************************************************************************
 *
 * This program and the accompanying materials are made available under the
 * terms of the Apache License, Version 2.0 which is available at
 * https://www.apache.org/licenses/LICENSE-2.0.
 *
 * SPDX-License-Identifier: Apache-2.0
 * ******************************************************************************
 */

package org.nd4j.presets;

import org.bytedeco.javacpp.ClassProperties;
import org.bytedeco.javacpp.Loader;

import java.io.BufferedReader;
import java.io.File;
import java.io.IOException;
import java.io.InputStream;
import java.io.InputStreamReader;
import java.io.OutputStream;
import java.net.URL;
import java.nio.channels.FileChannel;
import java.nio.channels.FileLock;
import java.nio.charset.StandardCharsets;
import java.nio.file.AtomicMoveNotSupportedException;
import java.nio.file.FileAlreadyExistsException;
import java.nio.file.Files;
import java.nio.file.LinkOption;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.nio.file.StandardOpenOption;
import java.nio.file.StandardCopyOption;
import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Map;
import java.util.Properties;
import java.util.Set;
import java.util.regex.Pattern;

/**
 * Aligns JavaCPP's dependent-library list with the project-managed shared
 * compiler runtimes selected by CMake's {@code StageSharedRuntime.cmake}.
 */
public final class SharedCompilerRuntime {

    public static final String MANIFEST_NAME = "shared-runtime-manifest.txt";
    public static final String SPLIT_BINARY_MANIFEST_NAME =
            "split-binary-manifest.txt";
    private static final String MANIFEST_FORMAT =
            "# nd4j-shared-runtime-manifest-v1";
    private static final String SPLIT_BINARY_MANIFEST_FORMAT =
            "# nd4j-split-binary-manifest-v1";
    private static final String SPLIT_BINARY_COUNT_PREFIX = "# binary-count=";
    private static final String RUNTIME_COUNT_PREFIX = "# runtime-count=";
    private static final String RUNTIME_ALIAS_COUNT_PREFIX =
            "# runtime-alias-count=";
    private static final String RUNTIME_ALIAS_PREFIX = "# runtime-alias=";
    private static final String RESOURCE_COUNT_PREFIX = "# resource-count=";
    private static final String RESOURCE_PREFIX = "# resource=";
    private static final String RUNTIME_ALIAS_SEPARATOR = "->";
    private static final String BUILD_TOOLCHAIN_NAME =
            "javacpp-build-toolchain.properties";
    private static final String ND4J_SHARED_RUNTIME_PATH_PROPERTY =
            "org.nd4j.presets.sharedRuntimePath";
    private static final String JAVACPP_LIBRARY_PATH_PROPERTY =
            "org.bytedeco.javacpp.library.path";

    private SharedCompilerRuntime() {
    }

    /**
     * Adds the exact CMake-selected compiler runtimes to JavaCPP's preload list.
     *
     * @param properties JavaCPP platform properties
     * @param presetClass preset class whose class loader owns the classifier
     * @param resourceRoot package-relative classifier root, ending in {@code /}
     * @return number of compiler runtimes added to the preload list
     */
    public static int configure(
            ClassProperties properties,
            Class<?> presetClass,
            String resourceRoot) {
        return configure(properties, presetClass, resourceRoot, null);
    }

    /**
     * Adds the exact CMake-selected compiler runtimes using one already-resolved
     * bundled classifier extension when JavaCPP has no explicit extension.
     */
    public static int configure(
            ClassProperties properties,
            Class<?> presetClass,
            String resourceRoot,
            String effectiveBundledExtension) {
        String platform = properties.getProperty("platform");
        if (platform == null || platform.isEmpty()) {
            throw new IllegalStateException(
                    "JavaCPP ClassProperties has no platform");
        }
        RuntimeManifest manifest;
        if (Loader.isLoadLibraries()) {
            Properties configuredProperties = Loader.loadProperties();
            String configuredPlatform =
                    configuredProperties.getProperty("platform");
            if (!platform.equals(configuredPlatform)) {
                throw new IllegalStateException(
                        "JavaCPP platform mismatch: ClassProperties platform='"
                                + platform + "', configured platform='"
                                + configuredPlatform + "'");
            }
            Path externalManifest = findExternalRuntimeManifest();
            if (externalManifest != null) {
                manifest = readExternalRuntimeManifest(externalManifest);
            } else {
                String configuredExtension =
                        configuredProperties.getProperty("platform.extension");
                if ((configuredExtension == null || configuredExtension.isEmpty())
                        && effectiveBundledExtension != null
                        && !effectiveBundledExtension.isEmpty()) {
                    if (!properties.get("platform.extension")
                            .contains(effectiveBundledExtension)) {
                        throw new IllegalStateException(
                                "Resolved compiler runtime extension '"
                                        + effectiveBundledExtension
                                        + "' is not declared by the preset");
                    }
                    configuredExtension = effectiveBundledExtension;
                }
                manifest = readBundledManifest(
                        presetClass,
                        resourceRoot,
                        platform,
                        configuredExtension,
                        properties.get("platform.extension"));
            }
        } else {
            Path manifestPath = findBuildManifest(properties);
            if (manifestPath == null) {
                throw new IllegalStateException(
                        "The native build did not produce " + MANIFEST_NAME
                                + " in any JavaCPP platform.linkpath");
            }
            manifest = readBuildManifest(manifestPath);
            configureBuildToolchain(properties, manifestPath.getParent());
            configureBuildLinking(properties, manifestPath.getParent(), platform);
        }

        if (manifest.splitRuntimeDirectory != null) {
            List<String> preloadPaths = properties.get("platform.preloadpath");
            String splitDir = manifest.splitRuntimeDirectory.toString();
            preloadPaths.remove(splitDir);
            preloadPaths.add(0, splitDir);
            if (Loader.isLoadLibraries()) {
                List<String> linkPaths = properties.get("platform.linkpath");
                linkPaths.remove(splitDir);
                linkPaths.add(0, splitDir);
            }
        }

        List<String> preloads = properties.get("platform.preload");
        int insertionIndex = 0;
        int added = 0;
        for (String runtimeName : manifest.runtimeNames) {
            String runtimeSpec = runtimeSpec(runtimeName);
            if (!preloads.contains(runtimeSpec)) {
                preloads.add(insertionIndex++, runtimeSpec);
                added++;
            }
        }
        return added;
    }

    private static Path findBuildManifest(ClassProperties properties) {
        for (String linkPath : properties.get("platform.linkpath")) {
            Path manifest = Paths.get(linkPath, MANIFEST_NAME);
            if (Files.isRegularFile(manifest)) {
                return manifest.toAbsolutePath().normalize();
            }
        }
        return null;
    }

    private static RuntimeManifest readBuildManifest(Path manifest) {
        try (BufferedReader reader = Files.newBufferedReader(
                manifest, StandardCharsets.UTF_8)) {
            return readRuntimeManifest(reader, manifest.toString());
        } catch (IOException e) {
            throw new IllegalStateException(
                    "Cannot read compiler runtime manifest " + manifest, e);
        }
    }

    private static Path findExternalRuntimeManifest() {
        Set<Path> manifests = new LinkedHashSet<>();
        collectExternalRuntimeManifests(
                System.getProperty(ND4J_SHARED_RUNTIME_PATH_PROPERTY), manifests);
        collectExternalRuntimeManifests(
                System.getProperty(JAVACPP_LIBRARY_PATH_PROPERTY), manifests);
        if (manifests.size() > 1) {
            throw new IllegalStateException(
                    "Multiple external compiler runtime manifests found in "
                            + ND4J_SHARED_RUNTIME_PATH_PROPERTY + " or "
                            + JAVACPP_LIBRARY_PATH_PROPERTY + ": " + manifests);
        }
        return manifests.isEmpty() ? null : manifests.iterator().next();
    }

    private static void collectExternalRuntimeManifests(
            String configuredPath, Set<Path> manifests) {
        if (configuredPath == null || configuredPath.isBlank()) {
            return;
        }
        for (String entry : configuredPath.split(
                Pattern.quote(File.pathSeparator), -1)) {
            if (entry.isBlank()) {
                continue;
            }
            Path manifest = Paths.get(entry).toAbsolutePath().normalize()
                    .resolve(MANIFEST_NAME);
            if (Files.isRegularFile(manifest)) {
                manifests.add(manifest);
            }
        }
    }

    private static RuntimeManifest readExternalRuntimeManifest(Path manifestPath) {
        RuntimeManifest manifest = readBuildManifest(manifestPath);
        Path runtimeDirectory = manifestPath.getParent();
        for (String runtimeName : manifest.runtimeNames) {
            Path runtime = runtimeDirectory.resolve(runtimeName);
            if (!Files.isRegularFile(runtime)) {
                throw new IllegalStateException(
                        "External compiler runtime manifest " + manifestPath
                                + " declares missing runtime " + runtimeName);
            }
        }
        for (Map.Entry<String, String> alias : manifest.runtimeAliases.entrySet()) {
            Path aliasPath = runtimeDirectory.resolve(alias.getKey());
            Path targetPath = runtimeDirectory.resolve(alias.getValue());
            try {
                if (!Files.isRegularFile(aliasPath)
                        || !Files.isSameFile(aliasPath, targetPath)) {
                    throw new IllegalStateException(
                            "External compiler runtime alias '" + alias.getKey()
                                    + "' does not resolve to canonical runtime '"
                                    + alias.getValue() + "' in " + runtimeDirectory);
                }
            } catch (IOException e) {
                throw new IllegalStateException(
                        "Cannot validate external compiler runtime alias '"
                                + alias.getKey() + "' in " + runtimeDirectory, e);
            }
        }
        for (String resourceName : manifest.resourceNames) {
            Path resource = runtimeDirectory.resolve(resourceName).normalize();
            if (!resource.startsWith(runtimeDirectory)
                    || !Files.isRegularFile(resource)) {
                throw new IllegalStateException(
                        "External compiler runtime manifest " + manifestPath
                                + " declares missing resource " + resourceName);
            }
            try {
                Loader.cacheResource(resource.toUri().toURL());
            } catch (IOException e) {
                throw new IllegalStateException(
                        "Cannot extract external runtime resource " + resourceName
                                + " from " + manifestPath, e);
            }
        }
        return manifest;
    }

    private static void configureBuildToolchain(
            ClassProperties properties, Path runtimeDirectory) {
        Path toolchain = runtimeDirectory.resolve(BUILD_TOOLCHAIN_NAME);
        if (!Files.isRegularFile(toolchain)) {
            throw new IllegalStateException(
                    "CMake did not produce JavaCPP build toolchain metadata "
                            + toolchain);
        }

        String compiler = null;
        String requestedCompiler = System.getProperty("javacpp.platform.compiler");
        if (properties.getProperty("platform").startsWith("android")
                && requestedCompiler != null
                && !requestedCompiler.isEmpty()) {
            // Android JavaCPP compilation is cross-compilation. The CMake manifest
            // describes the host compiler used to build the shared runtime, while
            // JavaCPP must use the API-specific NDK target wrapper selected by the
            // release shard.
            compiler = requestedCompiler;
        } else {
            try (BufferedReader reader = Files.newBufferedReader(
                    toolchain, StandardCharsets.UTF_8)) {
                String line;
                while ((line = reader.readLine()) != null) {
                    if (line.isEmpty() || line.startsWith("#")) {
                        continue;
                    }
                    String prefix = "platform.compiler=";
                    if (!line.startsWith(prefix) || compiler != null) {
                        throw new IllegalStateException(
                                "Invalid JavaCPP build toolchain metadata " + toolchain);
                    }
                    compiler = line.substring(prefix.length());
                }
            } catch (IOException e) {
                throw new IllegalStateException(
                        "Cannot read JavaCPP build toolchain metadata " + toolchain, e);
            }
        }

        if (compiler == null || compiler.isEmpty()) {
            throw new IllegalStateException(
                    "JavaCPP build toolchain metadata has no platform.compiler: "
                            + toolchain);
        }
        Path compilerPath = Paths.get(compiler);
        if (!compilerPath.isAbsolute() || !Files.isRegularFile(compilerPath)) {
            throw new IllegalStateException(
                    "CMake C++ compiler is not an absolute executable file: "
                            + compiler);
        }
        properties.setProperty("platform.compiler", compilerPath.toString());
        if (properties.getProperty("platform", "").startsWith("windows")
                && compilerPath.getParent() != null) {
            // Ensure JavaCPP copyLibs resolves MinGW runtime DLLs (libstdc++-6,
            // libgcc_s_seh-1, libwinpthread-1, libgomp-1) from the exact compiler
            // directory that built libnd4j instead of an unrelated toolchain earlier
            // on PATH (such as Git for Windows's ucrt64\bin).
            List<String> preloadPaths = properties.get("platform.preloadpath");
            String compilerDir = compilerPath.getParent().toString();
            preloadPaths.remove(compilerDir);
            preloadPaths.add(0, compilerDir);
        }
    }

    /**
     * Applies the build-time compiler and compiler-directory {@code platform.preloadpath}
     * on Windows when a CMake runtime manifest is present in {@code platform.linkpath},
     * without replacing inherited link paths (e.g. OpenBLAS in {@code Nd4jCpuPresets}).
     */
    public static void configureWindowsBuildToolchain(ClassProperties properties) {
        if (Loader.isLoadLibraries()) {
            return;
        }
        configureWindowsBuildToolchainUnchecked(properties);
    }

    static void configureWindowsBuildToolchainUnchecked(ClassProperties properties) {
        String platform = properties.getProperty("platform", "");
        if (!platform.startsWith("windows")) {
            return;
        }
        Path manifestPath = findBuildManifest(properties);
        if (manifestPath != null) {
            configureBuildToolchain(properties, manifestPath.getParent());
        }
    }

    private static void configureBuildLinking(
            ClassProperties properties, Path runtimeDirectory, String platform) {
        // The JNI wrapper directly links only the backend DSO. CMake has already
        // selected and staged that backend's project-managed compiler runtimes.
        List<String> linkPaths = properties.get("platform.linkpath");
        linkPaths.clear();
        linkPaths.add(runtimeDirectory.toString());
        properties.get("platform.linkresource").clear();

        // JavaCPP normally emits one absolute rpath for every build-time link path.
        // Keep link discovery (-L) but let the relocatable loader path own runtime
        // discovery, matching the backend DSO's CMake configuration.
        properties.remove("platform.linkpath.prefix2");

        String loaderToken = null;
        String loaderFlag = null;
        if (platform.startsWith("linux")) {
            loaderToken = "$ORIGIN";
            loaderFlag = "-Wl,-rpath,$ORIGIN/";
        } else if (platform.startsWith("macosx")) {
            loaderToken = "@loader_path";
            loaderFlag = "-Wl,-rpath,@loader_path";
        }
        if (loaderFlag != null) {
            String output = properties.getProperty("platform.compiler.output");
            if (output == null || output.isEmpty()) {
                throw new IllegalStateException(
                        "JavaCPP platform has no shared-library compiler output flags: "
                                + platform);
            }
            if (!output.contains(loaderToken)) {
                properties.setProperty(
                        "platform.compiler.output", loaderFlag + " " + output);
            }
        }
    }

    private static RuntimeManifest readBundledManifest(
            Class<?> presetClass,
            String resourceRoot,
            String platform,
            String configuredExtension,
            List<String> candidateExtensions) {
        Set<String> classifiers = new LinkedHashSet<>();
        if (configuredExtension != null && !configuredExtension.isEmpty()) {
            // An explicitly configured extension is exact. Falling back to another
            // classifier would silently mix native libraries from different artifacts.
            classifiers.add(platform + configuredExtension);
        } else {
            // JavaCPP searches annotation-provided extensions in reverse order so later
            // properties override earlier ones, then falls back to the base platform.
            for (int i = candidateExtensions.size() - 1; i >= 0; i--) {
                classifiers.add(platform + candidateExtensions.get(i));
            }
            classifiers.add(platform);
        }

        ClassLoader classLoader = presetClass.getClassLoader();
        Set<String> attemptedResources = new LinkedHashSet<>();
        for (String classifier : classifiers) {
            String resource = resourceRoot + classifier + "/" + MANIFEST_NAME;
            attemptedResources.add(resource);
            URL manifestUrl = classLoader.getResource(resource);
            if (manifestUrl == null) {
                continue;
            }

            try (InputStream input = manifestUrl.openStream();
                 BufferedReader reader = new BufferedReader(new InputStreamReader(
                         input, StandardCharsets.UTF_8))) {
                RuntimeManifest manifest = readRuntimeManifest(reader, resource);
                String runtimeResourceRoot = resourceRoot + classifier + "/";
                for (String runtimeName : manifest.runtimeNames) {
                    if (classLoader.getResource(runtimeResourceRoot
                            + runtimeName) == null) {
                        throw new IllegalStateException(
                                "Classifier '" + classifier
                                        + "' is missing runtime " + runtimeName
                                        + " declared by " + resource);
                    }
                }
                for (String runtimeAlias : manifest.runtimeAliases.keySet()) {
                    if (classLoader.getResource(runtimeResourceRoot
                            + runtimeAlias) == null) {
                        throw new IllegalStateException(
                                "Classifier '" + classifier
                                        + "' is missing compatibility alias "
                                        + runtimeAlias + " declared by " + resource);
                    }
                }
                File cachedManifest = Loader.cacheResource(manifestUrl);
                if (cachedManifest == null || !cachedManifest.isFile()) {
                    throw new IllegalStateException(
                            "Cannot extract compiler runtime manifest " + resource);
                }
                Path primaryCacheDirectory = cachedManifest.toPath()
                        .toAbsolutePath().normalize().getParent();
                boolean anySplit = materializeSplitRuntimes(
                        classLoader,
                        runtimeResourceRoot,
                        primaryCacheDirectory,
                        manifest,
                        resource);
                if (materializeSplitBinaries(
                        classLoader,
                        runtimeResourceRoot,
                        primaryCacheDirectory,
                        resource)) {
                    anySplit = true;
                }
                if (anySplit) {
                    manifest.splitRuntimeDirectory = primaryCacheDirectory;
                }
                materializeRuntimeAliases(
                        classLoader,
                        runtimeResourceRoot,
                        primaryCacheDirectory,
                        manifest,
                        resource);
                materializeRuntimeResources(
                        classLoader,
                        runtimeResourceRoot,
                        primaryCacheDirectory,
                        manifest,
                        resource);
                return manifest;
            } catch (IOException e) {
                throw new IllegalStateException(
                        "Cannot read compiler runtime manifest " + resource, e);
            }
        }

        String configured = configuredExtension == null
                || configuredExtension.isEmpty()
                ? "<none>" : "'" + configuredExtension + "'";
        throw new IllegalStateException(
                "No compiler runtime manifest matches JavaCPP platform configuration: "
                        + "platform='" + platform + "', configuredExtension="
                        + configured + ", candidateExtensions="
                        + candidateExtensions + ", attemptedResources="
                        + attemptedResources);
    }

    private static RuntimeManifest readRuntimeManifest(
            BufferedReader reader, String source) throws IOException {
        Set<String> runtimeNames = new LinkedHashSet<>();
        Map<String, String> runtimeAliases = new LinkedHashMap<>();
        Set<String> resourceNames = new LinkedHashSet<>();
        boolean formatSeen = false;
        Integer declaredCount = null;
        Integer declaredAliasCount = null;
        Integer declaredResourceCount = null;
        String line;
        while ((line = reader.readLine()) != null) {
            String runtimeName = line.trim();
            if (runtimeName.isEmpty()) {
                continue;
            }
            if (runtimeName.equals(MANIFEST_FORMAT)) {
                if (formatSeen) {
                    throw new IllegalStateException(
                            "Duplicate format marker in compiler runtime manifest "
                                    + source);
                }
                formatSeen = true;
                continue;
            }
            if (runtimeName.startsWith(RUNTIME_COUNT_PREFIX)) {
                if (declaredCount != null) {
                    throw new IllegalStateException(
                            "Duplicate runtime count in compiler runtime manifest "
                                    + source);
                }
                String count = runtimeName.substring(RUNTIME_COUNT_PREFIX.length());
                try {
                    declaredCount = Integer.valueOf(count);
                } catch (NumberFormatException e) {
                    throw new IllegalStateException(
                            "Invalid runtime count '" + count
                                    + "' in compiler runtime manifest " + source,
                            e);
                }
                if (declaredCount < 0) {
                    throw new IllegalStateException(
                            "Negative runtime count in compiler runtime manifest "
                                    + source);
                }
                continue;
            }
            if (runtimeName.startsWith(RUNTIME_ALIAS_COUNT_PREFIX)) {
                if (declaredAliasCount != null) {
                    throw new IllegalStateException(
                            "Duplicate runtime alias count in compiler runtime manifest "
                                    + source);
                }
                String count = runtimeName.substring(
                        RUNTIME_ALIAS_COUNT_PREFIX.length());
                try {
                    declaredAliasCount = Integer.valueOf(count);
                } catch (NumberFormatException e) {
                    throw new IllegalStateException(
                            "Invalid runtime alias count '" + count
                                    + "' in compiler runtime manifest " + source,
                            e);
                }
                if (declaredAliasCount < 0) {
                    throw new IllegalStateException(
                            "Negative runtime alias count in compiler runtime manifest "
                                    + source);
                }
                continue;
            }
            if (runtimeName.startsWith(RESOURCE_COUNT_PREFIX)) {
                if (declaredResourceCount != null) {
                    throw new IllegalStateException(
                            "Duplicate resource count in compiler runtime manifest "
                                    + source);
                }
                String count = runtimeName.substring(RESOURCE_COUNT_PREFIX.length());
                try {
                    declaredResourceCount = Integer.valueOf(count);
                } catch (NumberFormatException e) {
                    throw new IllegalStateException(
                            "Invalid resource count '" + count
                                    + "' in compiler runtime manifest " + source,
                            e);
                }
                if (declaredResourceCount < 0) {
                    throw new IllegalStateException(
                            "Negative resource count in compiler runtime manifest "
                                    + source);
                }
                continue;
            }
            if (runtimeName.startsWith(RESOURCE_PREFIX)) {
                String resourceName = runtimeName.substring(RESOURCE_PREFIX.length());
                validateResourceName(resourceName, source);
                if (!resourceNames.add(resourceName)) {
                    throw new IllegalStateException(
                            "Duplicate resource '" + resourceName
                                    + "' in compiler runtime manifest " + source);
                }
                continue;
            }
            if (runtimeName.startsWith(RUNTIME_ALIAS_PREFIX)) {
                String mapping = runtimeName.substring(RUNTIME_ALIAS_PREFIX.length());
                int separator = mapping.indexOf(RUNTIME_ALIAS_SEPARATOR);
                if (separator <= 0 || separator + RUNTIME_ALIAS_SEPARATOR.length()
                        >= mapping.length()
                        || mapping.indexOf(RUNTIME_ALIAS_SEPARATOR,
                        separator + RUNTIME_ALIAS_SEPARATOR.length()) >= 0) {
                    throw new IllegalStateException(
                            "Invalid runtime alias mapping '" + mapping
                                    + "' in compiler runtime manifest " + source);
                }
                String alias = mapping.substring(0, separator);
                String target = mapping.substring(
                        separator + RUNTIME_ALIAS_SEPARATOR.length());
                validateRuntimeName(alias, source);
                validateRuntimeName(target, source);
                if (runtimeAliases.put(alias, target) != null) {
                    throw new IllegalStateException(
                            "Duplicate runtime alias '" + alias
                                    + "' in compiler runtime manifest " + source);
                }
                continue;
            }
            if (runtimeName.startsWith("#")) {
                continue;
            }
            validateRuntimeName(runtimeName, source);
            runtimeNames.add(runtimeName);
        }
        if (!formatSeen || declaredCount == null) {
            throw new IllegalStateException(
                    "Compiler runtime manifest " + source
                            + " has no supported format/count header");
        }
        if (declaredCount != runtimeNames.size()) {
            throw new IllegalStateException(
                    "Compiler runtime manifest " + source + " declares "
                            + declaredCount + " runtimes but contains "
                            + runtimeNames.size());
        }
        if (!runtimeAliases.isEmpty() && declaredAliasCount == null) {
            throw new IllegalStateException(
                    "Compiler runtime manifest " + source
                            + " declares runtime aliases without an alias count");
        }
        if (declaredAliasCount != null
                && declaredAliasCount != runtimeAliases.size()) {
            throw new IllegalStateException(
                    "Compiler runtime manifest " + source + " declares "
                            + declaredAliasCount + " runtime aliases but contains "
                            + runtimeAliases.size());
        }
        if (!resourceNames.isEmpty() && declaredResourceCount == null) {
            throw new IllegalStateException(
                    "Compiler runtime manifest " + source
                            + " declares resources without a resource count");
        }
        if (declaredResourceCount != null
                && declaredResourceCount != resourceNames.size()) {
            throw new IllegalStateException(
                    "Compiler runtime manifest " + source + " declares "
                            + declaredResourceCount + " resources but contains "
                            + resourceNames.size());
        }
        for (Map.Entry<String, String> alias : runtimeAliases.entrySet()){
            if (runtimeNames.contains(alias.getKey())) {
                throw new IllegalStateException(
                        "Compiler runtime manifest " + source
                                + " lists compatibility alias '" + alias.getKey()
                                + "' as a preload runtime");
            }
            if (!runtimeNames.contains(alias.getValue())) {
                throw new IllegalStateException(
                        "Compiler runtime manifest " + source
                                + " maps compatibility alias '" + alias.getKey()
                                + "' to missing canonical runtime '"
                                + alias.getValue() + "'");
            }
        }
        return new RuntimeManifest(runtimeNames, runtimeAliases, resourceNames);
    }

    private static void validateResourceName(String resourceName, String source) {
        if (resourceName.isEmpty()
                || resourceName.startsWith("/")
                || resourceName.startsWith("\\")
                || resourceName.contains("\\")
                || resourceName.contains("../")
                || resourceName.equals("..")
                || !(resourceName.startsWith("rocblas/library/")
                || resourceName.startsWith(".kpack/")
                || resourceName.equals("mlx.metallib"))) {
            throw new IllegalStateException(
                    "Invalid runtime resource path '" + resourceName
                            + "' in compiler runtime manifest " + source);
        }
    }

    private static void validateRuntimeName(String runtimeName, String source) {
        if (!runtimeName.matches("[A-Za-z0-9][A-Za-z0-9._+@-]*")) {
            throw new IllegalStateException(
                    "Invalid shared-library loader name '" + runtimeName
                            + "' in compiler runtime manifest " + source);
        }
    }

    private static synchronized boolean materializeSplitRuntimes(
            ClassLoader classLoader,
            String runtimeResourceRoot,
            Path primaryCacheDirectory,
            RuntimeManifest manifest,
            String source) throws IOException {
        if (manifest.runtimeNames.isEmpty()) {
            return false;
        }
        boolean anySplit = false;
        Map<String, Path> splitTargets = new LinkedHashMap<>();
        for (String runtimeName : manifest.runtimeNames) {
            URL runtimeResource = classLoader.getResource(
                    runtimeResourceRoot + runtimeName);
            File cachedRuntime = runtimeResource == null
                    ? null : Loader.cacheResource(runtimeResource);
            if (cachedRuntime == null || !cachedRuntime.isFile()) {
                throw new IllegalStateException(
                        "Cannot extract runtime '" + runtimeName
                                + "' declared by " + source);
            }
            Path cachedPath = cachedRuntime.toPath().toAbsolutePath().normalize();
            if (!primaryCacheDirectory.equals(cachedPath.getParent())) {
                anySplit = true;
                splitTargets.put(runtimeName, cachedPath);
            }
        }
        if (!anySplit) {
            return false;
        }

        Path lockPath = primaryCacheDirectory.resolve(
                ".nd4j-shared-runtime-split.lock");
        try (FileChannel channel = FileChannel.open(
                lockPath, StandardOpenOption.CREATE, StandardOpenOption.WRITE);
             FileLock ignored = channel.lock()) {
            for (Map.Entry<String, Path> entry : splitTargets.entrySet()) {
                String runtimeName = entry.getKey();
                Path targetPath = entry.getValue();
                Path coLocated = primaryCacheDirectory.resolve(runtimeName).normalize();
                if (!primaryCacheDirectory.equals(coLocated.getParent())) {
                    throw new IllegalStateException(
                            "Split runtime escapes JavaCPP cache directory: "
                                    + runtimeName);
                }
                if (Files.exists(coLocated, LinkOption.NOFOLLOW_LINKS)
                        && Files.isSameFile(coLocated, targetPath)) {
                    continue;
                }
                Files.deleteIfExists(coLocated);
                try {
                    Files.createSymbolicLink(coLocated, targetPath);
                } catch (IOException | UnsupportedOperationException
                         | SecurityException symbolicLinkError) {
                    Files.deleteIfExists(coLocated);
                    try {
                        Files.createLink(coLocated, targetPath);
                    } catch (FileAlreadyExistsException race) {
                        if (!Files.isSameFile(coLocated, targetPath)) {
                            throw race;
                        }
                    } catch (IOException | UnsupportedOperationException
                             | SecurityException hardLinkError) {
                        Files.copy(
                                targetPath,
                                coLocated,
                                StandardCopyOption.REPLACE_EXISTING);
                    }
                }
                if (!Files.isRegularFile(coLocated)) {
                    throw new IllegalStateException(
                            "Cannot co-locate split runtime '" + runtimeName
                                    + "' into " + primaryCacheDirectory
                                    + " declared by " + source);
                }
            }
        }
        return true;
    }

    private static synchronized boolean materializeSplitBinaries(
            ClassLoader classLoader,
            String runtimeResourceRoot,
            Path primaryCacheDirectory,
            String source) throws IOException {
        String manifestResource = runtimeResourceRoot + SPLIT_BINARY_MANIFEST_NAME;
        URL splitManifestUrl = classLoader.getResource(manifestResource);
        if (splitManifestUrl == null) {
            return false;
        }
        List<SplitBinarySpec> specs;
        try (InputStream stream = splitManifestUrl.openStream();
             BufferedReader reader = new BufferedReader(
                     new InputStreamReader(stream, StandardCharsets.UTF_8))) {
            specs = readSplitBinaryManifest(reader, manifestResource);
        }
        if (specs.isEmpty()) {
            return false;
        }

        Path lockPath = primaryCacheDirectory.resolve(
                ".nd4j-shared-runtime-split.lock");
        try (FileChannel channel = FileChannel.open(
                lockPath, StandardOpenOption.CREATE, StandardOpenOption.WRITE);
             FileLock ignored = channel.lock()) {
            for (SplitBinarySpec spec : specs) {
                Path targetPath = primaryCacheDirectory.resolve(spec.binaryName).normalize();
                if (!primaryCacheDirectory.equals(targetPath.getParent())) {
                    throw new IllegalStateException(
                            "Split binary escapes JavaCPP cache directory: "
                                    + spec.binaryName);
                }
                Path markerPath = primaryCacheDirectory.resolve(
                        "." + spec.binaryName + ".sha256").normalize();
                if (Files.isRegularFile(targetPath)
                        && Files.size(targetPath) == spec.expectedSize
                        && Files.isRegularFile(markerPath)
                        && spec.expectedSha256.equals(
                                Files.readString(markerPath, StandardCharsets.UTF_8).trim())) {
                    continue;
                }

                Path tempPath = primaryCacheDirectory.resolve(
                        "." + spec.binaryName + ".reassemble.tmp");
                Files.deleteIfExists(tempPath);
                MessageDigest digest;
                try {
                    digest = MessageDigest.getInstance("SHA-256");
                } catch (NoSuchAlgorithmException e) {
                    throw new IllegalStateException("SHA-256 MessageDigest unavailable", e);
                }
                long written = 0L;
                byte[] buffer = new byte[1024 * 1024];
                try (OutputStream output = Files.newOutputStream(
                        tempPath,
                        StandardOpenOption.CREATE,
                        StandardOpenOption.TRUNCATE_EXISTING,
                        StandardOpenOption.WRITE)) {
                    for (String chunkName : spec.chunkNames) {
                        String chunkResource = runtimeResourceRoot + chunkName;
                        try (InputStream chunkStream =
                                classLoader.getResourceAsStream(chunkResource)) {
                            if (chunkStream == null) {
                                throw new IllegalStateException(
                                        "Split binary chunk '" + chunkResource
                                                + "' declared by " + manifestResource
                                                + " (from " + source
                                                + ") is missing; ensure all -depsN classifier JARs are on the classpath");
                            }
                            int read;
                            while ((read = chunkStream.read(buffer)) != -1) {
                                digest.update(buffer, 0, read);
                                output.write(buffer, 0, read);
                                written += read;
                            }
                        }
                    }
                }
                String actualSha256 = toHexLower(digest.digest());
                if (written != spec.expectedSize || !spec.expectedSha256.equals(actualSha256)) {
                    Files.deleteIfExists(tempPath);
                    throw new IllegalStateException(
                            "Split binary integrity mismatch for '" + spec.binaryName
                                    + "' declared by " + manifestResource
                                    + ": expected size=" + spec.expectedSize
                                    + " sha256=" + spec.expectedSha256
                                    + ", got size=" + written
                                    + " sha256=" + actualSha256);
                }
                try {
                    Files.move(
                            tempPath,
                            targetPath,
                            StandardCopyOption.REPLACE_EXISTING,
                            StandardCopyOption.ATOMIC_MOVE);
                } catch (AtomicMoveNotSupportedException fallback) {
                    Files.move(
                            tempPath,
                            targetPath,
                            StandardCopyOption.REPLACE_EXISTING);
                }
                Files.writeString(markerPath, actualSha256 + "\n", StandardCharsets.UTF_8);
            }
        }
        return true;
    }

    private static List<SplitBinarySpec> readSplitBinaryManifest(
            BufferedReader reader, String source) throws IOException {
        boolean formatSeen = false;
        Integer declaredCount = null;
        List<SplitBinarySpec> specs = new ArrayList<>();
        Set<String> seenNames = new LinkedHashSet<>();
        String line;
        while ((line = reader.readLine()) != null) {
            String trimmed = line.trim();
            if (trimmed.isEmpty()) {
                continue;
            }
            if (trimmed.equals(SPLIT_BINARY_MANIFEST_FORMAT)) {
                if (formatSeen) {
                    throw new IllegalStateException(
                            "Duplicate format marker in split binary manifest " + source);
                }
                formatSeen = true;
                continue;
            }
            if (trimmed.startsWith(SPLIT_BINARY_COUNT_PREFIX)) {
                if (declaredCount != null) {
                    throw new IllegalStateException(
                            "Duplicate binary count in split binary manifest " + source);
                }
                String count = trimmed.substring(SPLIT_BINARY_COUNT_PREFIX.length());
                try {
                    declaredCount = Integer.valueOf(count);
                } catch (NumberFormatException e) {
                    throw new IllegalStateException(
                            "Invalid binary count '" + count
                                    + "' in split binary manifest " + source, e);
                }
                if (declaredCount < 0) {
                    throw new IllegalStateException(
                            "Negative binary count in split binary manifest " + source);
                }
                continue;
            }
            if (trimmed.startsWith("#")) {
                continue;
            }
            String[] fields = trimmed.split("\\|", -1);
            if (fields.length != 4
                    || !fields[1].startsWith("sha256=")
                    || !fields[2].startsWith("size=")
                    || !fields[3].startsWith("chunks=")) {
                throw new IllegalStateException(
                        "Invalid entry '" + trimmed + "' in split binary manifest " + source);
            }
            String binaryName = fields[0];
            validateRuntimeName(binaryName, source);
            if (!seenNames.add(binaryName)) {
                throw new IllegalStateException(
                        "Duplicate split binary '" + binaryName
                                + "' in split binary manifest " + source);
            }
            String sha256 = fields[1].substring("sha256=".length());
            if (sha256.length() != 64 || !sha256.matches("[0-9a-f]{64}")) {
                throw new IllegalStateException(
                        "Invalid SHA-256 '" + sha256 + "' for split binary '"
                                + binaryName + "' in " + source);
            }
            long expectedSize;
            try {
                expectedSize = Long.parseLong(fields[2].substring("size=".length()));
            } catch (NumberFormatException e) {
                throw new IllegalStateException(
                        "Invalid size for split binary '" + binaryName + "' in " + source, e);
            }
            if (expectedSize <= 0L) {
                throw new IllegalStateException(
                        "Non-positive size for split binary '" + binaryName + "' in " + source);
            }
            String rawChunks = fields[3].substring("chunks=".length());
            if (rawChunks.isEmpty()) {
                throw new IllegalStateException(
                        "Empty chunk list for split binary '" + binaryName + "' in " + source);
            }
            List<String> chunkNames = new ArrayList<>();
            for (String chunkName : rawChunks.split(",", -1)) {
                validateRuntimeName(chunkName, source);
                chunkNames.add(chunkName);
            }
            specs.add(new SplitBinarySpec(binaryName, sha256, expectedSize, chunkNames));
        }
        if (!formatSeen || declaredCount == null) {
            throw new IllegalStateException(
                    "Split binary manifest " + source
                            + " has no supported format/count header");
        }
        if (declaredCount != specs.size()) {
            throw new IllegalStateException(
                    "Split binary manifest " + source + " declares "
                            + declaredCount + " binaries but contains " + specs.size());
        }
        return specs;
    }

    private static String toHexLower(byte[] bytes) {
        StringBuilder builder = new StringBuilder(bytes.length * 2);
        for (byte value : bytes) {
            builder.append(Character.forDigit((value >>> 4) & 0xF, 16));
            builder.append(Character.forDigit(value & 0xF, 16));
        }
        return builder.toString();
    }

    private static final class SplitBinarySpec {
        final String binaryName;
        final String expectedSha256;
        final long expectedSize;
        final List<String> chunkNames;

        SplitBinarySpec(
                String binaryName,
                String expectedSha256,
                long expectedSize,
                List<String> chunkNames) {
            this.binaryName = binaryName;
            this.expectedSha256 = expectedSha256;
            this.expectedSize = expectedSize;
            this.chunkNames = chunkNames;
        }
    }

    private static synchronized void materializeRuntimeResources(
            ClassLoader classLoader,
            String runtimeResourceRoot,
            Path cacheDirectory,
            RuntimeManifest manifest,
            String source) throws IOException {
        if (manifest.resourceNames.isEmpty()) {
            return;
        }
        if (manifest.runtimeNames.isEmpty()) {
            throw new IllegalStateException(
                    "Compiler runtime manifest " + source
                            + " declares resources without a runtime directory");
        }

        Path lockPath = cacheDirectory.resolve(".nd4j-shared-runtime-resources.lock");
        try (FileChannel channel = FileChannel.open(
                lockPath, StandardOpenOption.CREATE, StandardOpenOption.WRITE);
             FileLock ignored = channel.lock()) {
            for (String resourceName : manifest.resourceNames) {
                URL resource = classLoader.getResource(
                        runtimeResourceRoot + resourceName);
                if (resource == null) {
                    throw new IllegalStateException(
                            "Classifier resource '" + resourceName
                                    + "' declared by " + source + " is missing");
                }
                Path destination = cacheDirectory.resolve(resourceName)
                        .toAbsolutePath().normalize();
                if (!destination.startsWith(cacheDirectory)) {
                    throw new IllegalStateException(
                            "Classifier resource escapes JavaCPP cache directory: "
                                    + resourceName);
                }
                Files.createDirectories(destination.getParent());
                File refreshed = Loader.cacheResource(resource);
                if (refreshed == null || !refreshed.isFile()) {
                    throw new IllegalStateException(
                            "Cannot refresh classifier resource '" + resourceName
                                    + "' declared by " + source);
                }
                Path refreshedPath = refreshed.toPath().toAbsolutePath().normalize();
                if (!destination.equals(refreshedPath)) {
                    Files.copy(
                            refreshedPath,
                            destination,
                            StandardCopyOption.REPLACE_EXISTING);
                }
                if (!Files.isRegularFile(destination)) {
                    throw new IllegalStateException(
                            "Cannot materialize classifier resource '" + resourceName
                                    + "' beside runtimes declared by " + source);
                }
            }
        }
    }

    private static synchronized void materializeRuntimeAliases(
            ClassLoader classLoader,
            String runtimeResourceRoot,
            Path cacheDirectory,
            RuntimeManifest manifest,
            String source) throws IOException {
        if (manifest.runtimeAliases.isEmpty()) {
            return;
        }

        Map<String, Path> canonicalPaths = new LinkedHashMap<>();
        for (String target : new LinkedHashSet<>(manifest.runtimeAliases.values())) {
            Path targetPath = cacheDirectory.resolve(target).normalize();
            if (!Files.isRegularFile(targetPath)) {
                URL targetResource = classLoader.getResource(
                        runtimeResourceRoot + target);
                File cachedTarget = targetResource == null
                        ? null : Loader.cacheResource(targetResource);
                if (cachedTarget == null || !cachedTarget.isFile()) {
                    throw new IllegalStateException(
                            "Cannot extract canonical runtime '" + target
                                    + "' declared by " + source);
                }
                targetPath = cachedTarget.toPath().toAbsolutePath().normalize();
                if (!cacheDirectory.equals(targetPath.getParent())) {
                    throw new IllegalStateException(
                            "Canonical runtime '" + target + "' declared by "
                                    + source + " was not co-located into "
                                    + cacheDirectory);
                }
            }
            canonicalPaths.put(target, targetPath);
        }

        Path lockPath = cacheDirectory.resolve(".nd4j-shared-runtime-aliases.lock");
        try (FileChannel channel = FileChannel.open(
                lockPath, StandardOpenOption.CREATE, StandardOpenOption.WRITE);
             FileLock ignored = channel.lock()) {
            for (Map.Entry<String, String> mapping
                    : manifest.runtimeAliases.entrySet()) {
                Path targetPath = canonicalPaths.get(mapping.getValue());
                Path aliasPath = cacheDirectory.resolve(mapping.getKey()).normalize();
                if (!cacheDirectory.equals(aliasPath.getParent())) {
                    throw new IllegalStateException(
                            "Runtime alias escapes JavaCPP cache directory: "
                                    + mapping.getKey());
                }
                if (Files.exists(aliasPath, LinkOption.NOFOLLOW_LINKS)
                        && Files.isSameFile(aliasPath, targetPath)) {
                    continue;
                }
                Files.deleteIfExists(aliasPath);
                try {
                    Files.createSymbolicLink(
                            aliasPath, Paths.get(targetPath.getFileName().toString()));
                } catch (IOException | UnsupportedOperationException
                         | SecurityException symbolicLinkError) {
                    Files.deleteIfExists(aliasPath);
                    try {
                        Files.createLink(aliasPath, targetPath);
                    } catch (FileAlreadyExistsException race) {
                        if (!Files.isSameFile(aliasPath, targetPath)) {
                            throw race;
                        }
                    } catch (IOException | UnsupportedOperationException
                             | SecurityException hardLinkError) {
                        hardLinkError.addSuppressed(symbolicLinkError);
                        throw new IllegalStateException(
                                "Cannot materialize runtime alias '"
                                        + mapping.getKey() + "' -> '"
                                        + mapping.getValue() + "' declared by "
                                        + source,
                                hardLinkError);
                    }
                }
                if (!Files.exists(aliasPath, LinkOption.NOFOLLOW_LINKS)
                        || !Files.isSameFile(aliasPath, targetPath)) {
                    throw new IllegalStateException(
                            "Runtime alias '" + mapping.getKey()
                                    + "' does not resolve to canonical runtime '"
                                    + mapping.getValue() + "'");
                }
            }
        }
    }

    private static final class RuntimeManifest {
        private final Set<String> runtimeNames;
        private final Map<String, String> runtimeAliases;
        private final Set<String> resourceNames;
        private Path splitRuntimeDirectory;

        private RuntimeManifest(
                Set<String> runtimeNames,
                Map<String, String> runtimeAliases,
                Set<String> resourceNames) {
            this.runtimeNames = runtimeNames;
            this.runtimeAliases = runtimeAliases;
            this.resourceNames = resourceNames;
        }
    }

    private static String runtimeSpec(String runtimeName) {
        String alias = runtimeName.replaceAll("[^A-Za-z0-9]", "_");
        return "nd4j_compiler_runtime_" + alias + ":"
                + runtimeName + "#" + runtimeName;
    }
}
