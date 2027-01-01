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

package org.nd4j.linalg.api.ops.contract;

import lombok.Getter;
import lombok.extern.slf4j.Slf4j;
import org.eclipse.deeplearning4j.nd4j.autodiff.samediff.OpTraits;
import org.nd4j.common.config.ND4JClassLoading;
import org.nd4j.linalg.api.ops.contract.KernelSpecGraphRewriter.RewriteRule;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.nativeblas.NativeOps;
import org.nd4j.nativeblas.NativeOpsHolder;
import org.nd4j.shade.jackson.databind.JsonNode;
import org.nd4j.shade.jackson.databind.ObjectMapper;

import java.io.ByteArrayOutputStream;
import java.io.File;
import java.io.IOException;
import java.io.InputStream;
import java.net.URL;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;
import java.util.ArrayList;
import java.util.Collections;
import java.util.Comparator;
import java.util.Enumeration;
import java.util.List;
import java.util.Locale;
import java.util.ServiceLoader;
import java.util.concurrent.CopyOnWriteArrayList;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.stream.Stream;

/**
 * Runtime side loader for custom KernelSpec math descriptors, ops, and per-backend tuning packs
 * (ADR-0141 / schemaVersion 1 &amp; 2).
 *
 * <p>Supports explicit loading ({@link #loadFromJson}, {@link #loadFromFile},
 * {@link #loadFromResource}, {@link #loadVerified}) as well as zero-code startup auto-discovery
 * ({@link #autoDiscover()}) from:
 * <ol>
 *   <li>Classpath manifests at {@code META-INF/nd4j/kernelspecs/manifest.json}</li>
 *   <li>{@link ServiceLoader} implementations of {@link KernelSpecPackProvider}</li>
 *   <li>Files/directories in {@code -Dnd4j.kernelspec.path}</li>
 *   <li>JSON packs in {@code ~/.nd4j/kernelspecs/} (overridable via {@code -Dnd4j.kernelspec.homeDir})</li>
 * </ol>
 */
@Slf4j
public final class KernelSpecSideLoader {

    public static final String MANIFEST_RESOURCE = "META-INF/nd4j/kernelspecs/manifest.json";
    public static final String PROP_AUTODISCOVER = "nd4j.kernelspec.autodiscover";
    public static final String PROP_PATH = "nd4j.kernelspec.path";
    public static final String PROP_HOME_DIR = "nd4j.kernelspec.homeDir";
    public static final String CURRENT_DL4J_VERSION = "1.0.0";

    private static final String ERROR_PREFIX = "ERROR:";
    private static final ObjectMapper MAPPER = new ObjectMapper();
    private static final AtomicBoolean AUTO_DISCOVERED = new AtomicBoolean(false);
    private static final CopyOnWriteArrayList<DiscoveredPackRecord> DISCOVERED_PACKS = new CopyOnWriteArrayList<>();

    /** Audit record for one pack seen during {@link #autoDiscover()}. */
    @Getter
    public static final class DiscoveredPackRecord {
        private final String source;
        private final String bundleId;
        private final String status;
        private final String detail;
        private final String sha256;

        public DiscoveredPackRecord(String source, String bundleId, String status, String detail, String sha256) {
            this.source = source == null ? "" : source;
            this.bundleId = bundleId == null ? "" : bundleId;
            this.status = status == null ? "" : status;
            this.detail = detail == null ? "" : detail;
            this.sha256 = sha256 == null ? "" : sha256;
        }

        @Override
        public String toString() {
            return "[" + status + "] " + source
                    + (bundleId.isEmpty() ? "" : " bundle=" + bundleId)
                    + (detail.isEmpty() ? "" : " (" + detail + ")");
        }
    }

    private KernelSpecSideLoader() {
    }

    /**
     * Loads a JSON kernel-spec bundle string atomically.
     *
     * @throws IllegalArgumentException if JSON parsing, schema validation, or KernelSpec validation fails
     */
    public static void loadFromJson(String json) {
        loadFromJson(json, "");
    }

    /**
     * Loads a JSON kernel-spec bundle string atomically with a source hint for diagnostics.
     *
     * @throws IllegalArgumentException if JSON parsing, schema validation, or KernelSpec validation fails
     */
    public static void loadFromJson(String json, String sourceHint) {
        if (json == null || json.isEmpty()) {
            throw new IllegalArgumentException("KernelSpec JSON bundle must not be null or empty");
        }
        String bundleId = "";
        boolean hasNativeContent = true;
        List<RewriteRule> rewriteRules = Collections.emptyList();
        try {
            JsonNode root = MAPPER.readTree(json);
            if (root != null && root.isObject()) {
                bundleId = root.hasNonNull("bundleId") ? root.get("bundleId").asText() : "";
                if (bundleId.isEmpty()) {
                    bundleId = (sourceHint != null && !sourceHint.isEmpty())
                            ? sourceHint
                            : ("bundle-" + computeSha256Hex(json).substring(0, 12));
                }
                if (root.has("rewrites") && !root.get("rewrites").isNull()) {
                    rewriteRules = KernelSpecGraphRewriter.parseRules(root.get("rewrites"), bundleId);
                }
                boolean hasOps = root.has("ops") && root.get("ops").isArray() && root.get("ops").size() > 0;
                boolean hasTunings = root.has("tunings") && root.get("tunings").isArray() && root.get("tunings").size() > 0;
                boolean hasPolicies = root.has("policies") && root.get("policies").isArray() && root.get("policies").size() > 0;
                hasNativeContent = hasOps || hasTunings || hasPolicies || rewriteRules.isEmpty();
            }
        } catch (IllegalArgumentException e) {
            throw e;
        } catch (IOException ignored) {
            // Let native parser produce the exact syntax error message.
        }

        if (hasNativeContent) {
            NativeOps ops = NativeOpsHolder.getInstance().getDeviceNativeOps();
            String err = ops.loadCustomKernelSpecsFromJson(json, sourceHint == null ? "" : sourceHint);
            checkError("loadFromJson", err);
            refreshJavaCaches();
        }
        if (!rewriteRules.isEmpty()) {
            KernelSpecGraphRewriter.registerBundle(bundleId, rewriteRules);
        }
    }

    /**
     * Verifies {@code expectedSha256} (if non-empty) against the UTF-8 bytes of {@code json}
     * before loading it atomically. Fails closed on checksum mismatch.
     */
    public static void loadFromJsonWithSha256(String json, String expectedSha256, String sourceHint) {
        if (json == null || json.isEmpty()) {
            throw new IllegalArgumentException("KernelSpec JSON bundle must not be null or empty");
        }
        if (expectedSha256 != null && !expectedSha256.trim().isEmpty()) {
            String actual = computeSha256Hex(json);
            String expected = expectedSha256.trim().toLowerCase(Locale.ROOT);
            if (!actual.equals(expected)) {
                throw new IllegalArgumentException("KernelSpec SHA-256 mismatch for '" + sourceHint
                        + "': expected=" + expected + " actual=" + actual);
            }
        }
        loadFromJson(json, sourceHint);
    }

    /**
     * Computes the lowercase hex SHA-256 digest of {@code content} encoded as UTF-8.
     */
    public static String computeSha256Hex(String content) {
        try {
            MessageDigest md = MessageDigest.getInstance("SHA-256");
            byte[] digest = md.digest((content == null ? "" : content).getBytes(StandardCharsets.UTF_8));
            StringBuilder sb = new StringBuilder(digest.length * 2);
            for (byte b : digest) {
                sb.append(String.format("%02x", b & 0xff));
            }
            return sb.toString();
        } catch (NoSuchAlgorithmException e) {
            throw new IllegalStateException("SHA-256 MessageDigest unavailable", e);
        }
    }

    /**
     * Reads and loads a JSON kernel-spec bundle file from disk atomically.
     *
     * @throws IllegalArgumentException if the file cannot be read or validation fails
     */
    public static void loadFromFile(Path path) {
        if (path == null) {
            throw new IllegalArgumentException("KernelSpec path must not be null");
        }
        loadFromFile(path.toAbsolutePath().toString());
    }

    /**
     * Reads and loads a JSON kernel-spec bundle file from disk atomically.
     */
    public static void loadFromFile(File file) {
        if (file == null) {
            throw new IllegalArgumentException("KernelSpec file must not be null");
        }
        loadFromFile(file.getAbsolutePath());
    }

    /**
     * Reads and loads a JSON kernel-spec bundle file path from disk atomically.
     */
    public static void loadFromFile(String path) {
        if (path == null || path.isEmpty()) {
            throw new IllegalArgumentException("KernelSpec file path must not be null or empty");
        }
        NativeOps ops = NativeOpsHolder.getInstance().getDeviceNativeOps();
        String err = ops.loadCustomKernelSpecsFromFile(path);
        checkError("loadFromFile(" + path + ")", err);
        refreshJavaCaches();
    }

    /**
     * Loads a JSON kernel-spec bundle from a classpath resource.
     */
    public static void loadFromResource(String resourcePath) throws IOException {
        if (resourcePath == null || resourcePath.isEmpty()) {
            throw new IllegalArgumentException("KernelSpec resource path must not be null or empty");
        }
        String json = readClasspathResource(resourcePath);
        loadFromJson(json, "classpath:" + resourcePath);
    }

    /**
     * Transactionally loads a JSON bundle and verifies every embedded test case via
     * {@link KernelSpecTester}. If any verification check fails, the bundle is unloaded before
     * throwing {@link IllegalStateException}.
     */
    public static KernelSpecVerificationReport loadVerified(String json) {
        return KernelSpecTester.loadVerified(json);
    }

    /**
     * Transactionally loads a JSON bundle file from disk and verifies it against embedded or
     * external test vectors via {@link KernelSpecTester}.
     */
    public static KernelSpecVerificationReport loadVerified(Path bundlePath, Path testsPath) throws IOException {
        return KernelSpecTester.loadVerified(bundlePath, testsPath, true);
    }

    /**
     * Runs idempotent zero-code pack auto-discovery once per JVM (unless disabled via
     * {@code -Dnd4j.kernelspec.autodiscover=false}).
     */
    public static List<DiscoveredPackRecord> autoDiscover() {
        return autoDiscover(false);
    }

    /**
     * Discovers and loads compatible packs from classpath manifests, {@link KernelSpecPackProvider}
     * SPI services, {@code -Dnd4j.kernelspec.path}, and {@code ~/.nd4j/kernelspecs/}.
     *
     * @param force if true, runs discovery even if it already ran previously
     * @return immutable list of discovery audit records
     */
    public static List<DiscoveredPackRecord> autoDiscover(boolean force) {
        if (!force && !AUTO_DISCOVERED.compareAndSet(false, true)) {
            return getAutoDiscoveredPacks();
        }
        String enabled = System.getProperty(PROP_AUTODISCOVER, "true");
        if (!Boolean.parseBoolean(enabled)) {
            return Collections.emptyList();
        }

        List<DiscoveredPackRecord> records = new ArrayList<>();
        String activeBackend = detectCanonicalBackend();

        // 1. Classpath manifests (META-INF/nd4j/kernelspecs/manifest.json)
        discoverClasspathManifests(activeBackend, records);

        // 2. ServiceLoader<KernelSpecPackProvider>
        discoverServiceProviders(activeBackend, records);

        // 3. System property path list (-Dnd4j.kernelspec.path)
        String propPaths = System.getProperty(PROP_PATH, "");
        if (!propPaths.trim().isEmpty()) {
            String[] entries = propPaths.split("[" + File.pathSeparator + ",]");
            for (String entry : entries) {
                String trimmed = entry.trim();
                if (!trimmed.isEmpty()) {
                    discoverFilesystemPath(Paths.get(trimmed), activeBackend, "prop", records);
                }
            }
        }

        // 4. User home pack directory (~/.nd4j/kernelspecs or -Dnd4j.kernelspec.homeDir)
        String homeOverride = System.getProperty(PROP_HOME_DIR, "");
        Path homePacksDir = !homeOverride.trim().isEmpty()
                ? Paths.get(homeOverride.trim())
                : Paths.get(System.getProperty("user.home", "."), ".nd4j", "kernelspecs");
        if (Files.isDirectory(homePacksDir)) {
            discoverFilesystemPath(homePacksDir, activeBackend, "home", records);
        }

        if (force) {
            DISCOVERED_PACKS.clear();
        }
        DISCOVERED_PACKS.addAll(records);
        return Collections.unmodifiableList(records);
    }

    /**
     * Returns an immutable audit list of all packs discovered during {@link #autoDiscover()}.
     */
    public static List<DiscoveredPackRecord> getAutoDiscoveredPacks() {
        return Collections.unmodifiableList(new ArrayList<>(DISCOVERED_PACKS));
    }

    /**
     * Evaluates a bundle's optional {@code "compatibility"} object against the active backend
     * and DL4J version. Returns an empty string when compatible, or a human-readable skip reason.
     */
    public static String checkCompatibility(String bundleJson, String activeBackend) {
        if (bundleJson == null || bundleJson.isEmpty()) {
            return "empty bundle";
        }
        try {
            JsonNode root = MAPPER.readTree(bundleJson);
            JsonNode compat = root.get("compatibility");
            if (compat == null || !compat.isObject()) {
                return "";
            }
            return checkCompatibilityNode(compat, activeBackend);
        } catch (IOException e) {
            return "";
        }
    }

    /**
     * Unloads a previously loaded bundle by {@code bundleId}, restoring any overridden in-tree
     * specs back to their built-in definitions.
     */
    public static void unloadBundle(String bundleId) {
        if (bundleId == null || bundleId.isEmpty()) {
            throw new IllegalArgumentException("bundleId must not be null or empty");
        }
        boolean removedRewrites = KernelSpecGraphRewriter.unregisterBundle(bundleId);
        NativeOps ops = NativeOpsHolder.getInstance().getDeviceNativeOps();
        String err = ops.unloadCustomKernelSpecBundle(bundleId);
        if (err != null && !err.isEmpty()) {
            if (!removedRewrites) {
                checkError("unloadBundle(" + bundleId + ")", err);
            }
        } else {
            refreshJavaCaches();
        }
    }

    /**
     * Unloads all side-loaded bundles and restores all in-tree KernelSpec defaults.
     */
    public static void reset() {
        KernelSpecGraphRewriter.reset();
        NativeOps ops = NativeOpsHolder.getInstance().getDeviceNativeOps();
        ops.resetCustomKernelSpecs();
        refreshJavaCaches();
    }

    /**
     * Returns a human-readable summary of currently active side-loaded bundles, overrides,
     * generation, and content digest.
     */
    public static String describe() {
        NativeOps ops = NativeOpsHolder.getInstance().getDeviceNativeOps();
        String summary = ops.describeSideLoadedKernelSpecs();
        String base = summary == null ? "" : summary;
        return base + " " + KernelSpecGraphRewriter.describe();
    }

    private static void discoverClasspathManifests(String activeBackend, List<DiscoveredPackRecord> records) {
        ClassLoader cl = Thread.currentThread().getContextClassLoader();
        if (cl == null) {
            cl = KernelSpecSideLoader.class.getClassLoader();
        }
        if (cl == null) {
            return;
        }
        try {
            Enumeration<URL> urls = cl.getResources(MANIFEST_RESOURCE);
            while (urls.hasMoreElements()) {
                URL url = urls.nextElement();
                try (InputStream is = url.openStream()) {
                    String manifestJson = readStreamUtf8(is);
                    JsonNode root = MAPPER.readTree(manifestJson);
                    JsonNode packs = root.get("packs");
                    if (packs == null || !packs.isArray()) {
                        continue;
                    }
                    for (JsonNode entry : packs) {
                        String resPath = entry.hasNonNull("resource") ? entry.get("resource").asText() : "";
                        if (resPath.isEmpty()) {
                            continue;
                        }
                        String expectedSha = entry.hasNonNull("sha256") ? entry.get("sha256").asText() : "";
                        String manifestCompatErr = checkCompatibilityNode(entry, activeBackend);
                        if (!manifestCompatErr.isEmpty()) {
                            records.add(new DiscoveredPackRecord("manifest:" + resPath, "", "SKIPPED",
                                    manifestCompatErr, expectedSha));
                            continue;
                        }
                        String packJson = readClasspathResource(resPath);
                        loadDiscoveredJson(packJson, expectedSha, "manifest:" + resPath, activeBackend, records);
                    }
                } catch (Exception e) {
                    log.warn("Failed to process KernelSpec manifest {}: {}", url, e.getMessage());
                    records.add(new DiscoveredPackRecord("manifest:" + url, "", "FAILED", e.getMessage(), ""));
                }
            }
        } catch (IOException e) {
            log.warn("Failed to scan classpath for {}: {}", MANIFEST_RESOURCE, e.getMessage());
        }
    }

    private static void discoverServiceProviders(String activeBackend, List<DiscoveredPackRecord> records) {
        try {
            ServiceLoader<KernelSpecPackProvider> loader = ND4JClassLoading.loadService(KernelSpecPackProvider.class);
            List<KernelSpecPackProvider> providers = new ArrayList<>();
            for (KernelSpecPackProvider p : loader) {
                providers.add(p);
            }
            providers.sort(Comparator.comparingInt(KernelSpecPackProvider::priority)
                    .thenComparing(KernelSpecPackProvider::packId));
            for (KernelSpecPackProvider provider : providers) {
                String packId = provider.packId() == null ? provider.getClass().getSimpleName() : provider.packId();
                if (!provider.isCompatibleWithBackend(activeBackend)) {
                    records.add(new DiscoveredPackRecord("spi:" + packId, "", "SKIPPED",
                            "provider declined backend " + activeBackend, ""));
                    continue;
                }
                List<String> bundles = provider.jsonBundles();
                if (bundles == null) {
                    continue;
                }
                for (int i = 0; i < bundles.size(); i++) {
                    loadDiscoveredJson(bundles.get(i), "", "spi:" + packId + "[" + i + "]", activeBackend, records);
                }
            }
        } catch (Throwable t) {
            log.warn("Failed during KernelSpecPackProvider SPI discovery: {}", t.getMessage());
        }
    }

    private static void discoverFilesystemPath(Path path,
                                               String activeBackend,
                                               String origin,
                                               List<DiscoveredPackRecord> records) {
        List<Path> jsonFiles = new ArrayList<>();
        if (Files.isRegularFile(path)) {
            jsonFiles.add(path);
        } else if (Files.isDirectory(path)) {
            try (Stream<Path> stream = Files.list(path)) {
                stream.filter(p -> Files.isRegularFile(p) && p.getFileName().toString().endsWith(".json"))
                        .sorted(Comparator.comparing(p -> p.getFileName().toString()))
                        .forEach(jsonFiles::add);
            } catch (IOException e) {
                records.add(new DiscoveredPackRecord(origin + ":" + path, "", "FAILED", e.getMessage(), ""));
                return;
            }
        }
        for (Path file : jsonFiles) {
            try {
                String json = new String(Files.readAllBytes(file), StandardCharsets.UTF_8);
                loadDiscoveredJson(json, "", origin + ":" + file.toAbsolutePath(), activeBackend, records);
            } catch (IOException e) {
                records.add(new DiscoveredPackRecord(origin + ":" + file, "", "FAILED", e.getMessage(), ""));
            }
        }
    }

    private static void loadDiscoveredJson(String json,
                                           String expectedSha256,
                                           String source,
                                           String activeBackend,
                                           List<DiscoveredPackRecord> records) {
        if (json == null || json.trim().isEmpty()) {
            return;
        }
        String sha = computeSha256Hex(json);
        String bundleId = "";
        try {
            JsonNode root = MAPPER.readTree(json);
            if (root.hasNonNull("bundleId")) {
                bundleId = root.get("bundleId").asText();
            }
            if (expectedSha256 != null && !expectedSha256.trim().isEmpty()
                    && !sha.equals(expectedSha256.trim().toLowerCase(Locale.ROOT))) {
                throw new IllegalArgumentException("SHA-256 mismatch: expected=" + expectedSha256 + " actual=" + sha);
            }
            String compatErr = checkCompatibility(json, activeBackend);
            if (!compatErr.isEmpty()) {
                records.add(new DiscoveredPackRecord(source, bundleId, "SKIPPED", compatErr, sha));
                return;
            }
            loadFromJson(json, source);
            records.add(new DiscoveredPackRecord(source, bundleId, "LOADED", "", sha));
            log.info("Auto-loaded KernelSpec pack '{}' from {} (sha256={})",
                    bundleId.isEmpty() ? source : bundleId, source, sha.substring(0, 12));
        } catch (Exception e) {
            log.warn("Rejected auto-discovered KernelSpec pack from {}: {}", source, e.getMessage());
            records.add(new DiscoveredPackRecord(source, bundleId, "FAILED", e.getMessage(), sha));
        }
    }

    private static String checkCompatibilityNode(JsonNode node, String activeBackend) {
        if (node == null || !node.isObject()) {
            return "";
        }
        JsonNode backends = node.get("backends");
        if (backends != null && backends.isArray() && backends.size() > 0 && !activeBackend.isEmpty()) {
            boolean matched = false;
            for (JsonNode b : backends) {
                String tok = normalizeBackend(b.asText());
                if ("*".equals(tok) || tok.equals(activeBackend)) {
                    matched = true;
                    break;
                }
            }
            if (!matched) {
                return "incompatible backend '" + activeBackend + "'";
            }
        }
        if (node.hasNonNull("minDl4jVersion")) {
            String minVer = node.get("minDl4jVersion").asText().trim();
            if (!minVer.isEmpty() && compareSemver(CURRENT_DL4J_VERSION, minVer) < 0) {
                return "requires DL4J >= " + minVer + " (current " + CURRENT_DL4J_VERSION + ")";
            }
        }
        if (node.hasNonNull("maxDl4jVersion")) {
            String maxVer = node.get("maxDl4jVersion").asText().trim();
            if (!maxVer.isEmpty() && compareSemver(CURRENT_DL4J_VERSION, maxVer) > 0) {
                return "requires DL4J <= " + maxVer + " (current " + CURRENT_DL4J_VERSION + ")";
            }
        }
        return "";
    }

    static int compareSemver(String a, String b) {
        int[] pa = parseSemverParts(a);
        int[] pb = parseSemverParts(b);
        for (int i = 0; i < 3; i++) {
            if (pa[i] != pb[i]) {
                return Integer.compare(pa[i], pb[i]);
            }
        }
        return 0;
    }

    private static int[] parseSemverParts(String v) {
        int[] parts = new int[] {0, 0, 0};
        if (v == null || v.isEmpty()) {
            return parts;
        }
        String core = v.split("[-+]")[0];
        String[] toks = core.split("\\.");
        for (int i = 0; i < Math.min(3, toks.length); i++) {
            try {
                parts[i] = Integer.parseInt(toks[i].trim());
            } catch (NumberFormatException ignored) {
                parts[i] = 0;
            }
        }
        return parts;
    }

    public static String detectCanonicalBackend() {
        try {
            if (Nd4j.getBackend() != null) {
                String name = Nd4j.getBackend().getClass().getSimpleName().toLowerCase(Locale.ROOT);
                return normalizeBackend(name);
            }
        } catch (Throwable ignored) {
        }
        return "";
    }

    private static String normalizeBackend(String raw) {
        if (raw == null) {
            return "";
        }
        String l = raw.trim().toLowerCase(Locale.ROOT);
        if (l.isEmpty() || "*".equals(l) || "any".equals(l)) {
            return "*";
        }
        if (l.contains("vulkan") || l.contains("spirv")) {
            return "vulkan";
        }
        if (l.contains("cuda") || l.contains("cublas") || l.contains("triton") || l.contains("nvrtc") || l.contains("ptx")) {
            return "cuda";
        }
        if (l.contains("cpu") || l.contains("native")) {
            return "cpu";
        }
        return l;
    }

    private static String readClasspathResource(String resourcePath) throws IOException {
        ClassLoader cl = Thread.currentThread().getContextClassLoader();
        if (cl == null) {
            cl = KernelSpecSideLoader.class.getClassLoader();
        }
        try (InputStream is = cl.getResourceAsStream(resourcePath)) {
            if (is == null) {
                throw new IOException("KernelSpec classpath resource not found: " + resourcePath);
            }
            return readStreamUtf8(is);
        }
    }

    private static String readStreamUtf8(InputStream is) throws IOException {
        ByteArrayOutputStream baos = new ByteArrayOutputStream();
        byte[] buf = new byte[4096];
        int n;
        while ((n = is.read(buf)) >= 0) {
            baos.write(buf, 0, n);
        }
        return new String(baos.toByteArray(), StandardCharsets.UTF_8);
    }

    private static void checkError(String action, String err) {
        if (err != null && !err.isEmpty()) {
            String detail = err.startsWith(ERROR_PREFIX) ? err.substring(ERROR_PREFIX.length()) : err;
            throw new IllegalArgumentException("KernelSpecSideLoader." + action + " failed: " + detail);
        }
    }

    private static void refreshJavaCaches() {
        OpTraits.refresh();
        KernelSpecContract.refresh();
        if (Nd4j.getExecutioner() != null) {
            Nd4j.getExecutioner().refreshCustomOperations();
        }
    }
}
