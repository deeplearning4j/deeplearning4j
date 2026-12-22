/*
 * Copyright (c) Eclipse Deeplearning4j
 * SPDX-License-Identifier: Apache-2.0
 */
package org.nd4j.dsp.model;

import java.io.IOException;
import java.math.BigDecimal;
import java.nio.charset.StandardCharsets;
import java.nio.file.AtomicMoveNotSupportedException;
import java.nio.file.Files;
import java.nio.file.LinkOption;
import java.nio.file.Path;
import java.nio.file.StandardCopyOption;
import java.nio.file.StandardOpenOption;
import java.util.Map;
import java.util.Objects;
import java.util.Set;
import java.util.UUID;
import java.util.regex.Pattern;

/**
 * Strict SDX policy contract for Android Vulkan on-device SPIR-V compilation.
 *
 * <p>The policy binds one canonical SDZ to an exact target SoC and records the
 * GPU-only runtime requirements enforced when {@code libnd4jvulkan.so} compiles
 * MLIR to SPIR-V on device and persists Tier-1 SPIR-V + Tier-2 VkPipelineCache
 * entries into the app-owned device compilation cache.</p>
 */
public final class SdxVulkanDevicePolicy {
    public static final int FORMAT_VERSION = 1;
    public static final String FILE_NAME = "device-compilation-policy.json";
    public static final String POLICY_ABI =
            "sdx-vulkan-device-compilation-policy-v1";
    public static final String COMPILATION_LOCATION = "android-vulkan-device";

    private static final int MAX_POLICY_BYTES = 1024 * 1024;
    private static final Pattern SOC = Pattern.compile("[A-Za-z0-9._-]{1,128}");
    private static final Pattern SHA256 = Pattern.compile("[0-9a-f]{64}");
    private static final Set<String> FIELDS = Set.of(
            "formatVersion",
            "policyAbi",
            "target",
            "targetSoc",
            "sourceSha256",
            "allowCpuFallback",
            "compilationLocation",
            "persistentCache");

    private final String target;
    private final String targetSoc;
    private final String sourceSha256;

    private SdxVulkanDevicePolicy(
            String target,
            String targetSoc,
            String sourceSha256) {
        this.target = target;
        this.targetSoc = targetSoc;
        this.sourceSha256 = sourceSha256;
    }

    public static SdxVulkanDevicePolicy create(
            SdxTargetProfile target,
            String targetSoc,
            SdxSourceIdentity sourceIdentity) throws IOException {
        requireVulkanTarget(target);
        Objects.requireNonNull(sourceIdentity, "sourceIdentity");
        String soc = requireSoc(targetSoc);
        String sourceSha = requireSha256(
                sourceIdentity.sha256(), "source model SHA-256");
        return new SdxVulkanDevicePolicy(target.id(), soc, sourceSha);
    }

    public static SdxVulkanDevicePolicy load(Path input) throws IOException {
        Path path = Objects.requireNonNull(input, "input").toAbsolutePath().normalize();
        if (!Files.isRegularFile(path, LinkOption.NOFOLLOW_LINKS)
                || Files.isSymbolicLink(path)) {
            throw invalid("Vulkan device policy is missing: " + path);
        }
        long bytes = Files.size(path);
        if (bytes <= 0L || bytes > MAX_POLICY_BYTES) {
            throw invalid(
                    "Vulkan device policy must contain 1.." + MAX_POLICY_BYTES
                            + " bytes: " + path);
        }

        Map<String, Object> root = SdxQuantizationContract.parseJsonObject(
                Files.readString(path, StandardCharsets.UTF_8));
        if (!root.keySet().equals(FIELDS)) {
            throw invalid(
                    "Vulkan device policy fields must be exactly " + FIELDS
                            + ", found " + root.keySet());
        }
        requireInteger(root.get("formatVersion"), "formatVersion", FORMAT_VERSION);
        requireString(root.get("policyAbi"), "policyAbi", POLICY_ABI);
        String target = requireString(root.get("target"), "target");
        String soc = requireSoc(requireString(root.get("targetSoc"), "targetSoc"));
        String sourceSha = requireSha256(
                requireString(root.get("sourceSha256"), "sourceSha256"),
                "sourceSha256");
        requireBoolean(root.get("allowCpuFallback"), "allowCpuFallback", false);
        requireString(
                root.get("compilationLocation"),
                "compilationLocation",
                COMPILATION_LOCATION);
        requireBoolean(root.get("persistentCache"), "persistentCache", true);
        return new SdxVulkanDevicePolicy(target, soc, sourceSha);
    }

    public void validateFor(
            SdxTargetProfile expectedTarget,
            String expectedTargetSoc,
            SdxSourceIdentity expectedSource) throws IOException {
        requireVulkanTarget(expectedTarget);
        Objects.requireNonNull(expectedSource, "expectedSource");
        if (!expectedTarget.id().equals(target)) {
            throw invalid("target does not match " + expectedTarget.id());
        }
        if (expectedTargetSoc != null
                && !requireSoc(expectedTargetSoc).equals(targetSoc)) {
            throw invalid("targetSoc does not match requested SoC " + expectedTargetSoc);
        }
        if (!expectedSource.sha256().equals(sourceSha256)) {
            throw invalid("sourceSha256 does not match the canonical SDZ");
        }
    }

    public void write(Path output) throws IOException {
        Path destination = Objects.requireNonNull(output, "output")
                .toAbsolutePath().normalize();
        if (Files.isSymbolicLink(destination)) {
            throw invalid("Refusing to replace symbolic-link Vulkan policy: " + destination);
        }
        Path parent = destination.getParent();
        if (parent != null) {
            Files.createDirectories(parent);
        }
        Path temporary = destination.resolveSibling(
                "." + destination.getFileName() + "." + UUID.randomUUID() + ".pending");
        try {
            Files.writeString(
                    temporary,
                    canonicalJson(),
                    StandardCharsets.UTF_8,
                    StandardOpenOption.CREATE_NEW,
                    StandardOpenOption.WRITE);
            try {
                Files.move(
                        temporary,
                        destination,
                        StandardCopyOption.ATOMIC_MOVE,
                        StandardCopyOption.REPLACE_EXISTING);
            } catch (AtomicMoveNotSupportedException unsupported) {
                Files.move(
                        temporary,
                        destination,
                        StandardCopyOption.REPLACE_EXISTING);
            }
        } finally {
            Files.deleteIfExists(temporary);
        }
    }

    public String target() {
        return target;
    }

    public String targetSoc() {
        return targetSoc;
    }

    public String sourceSha256() {
        return sourceSha256;
    }

    public String policyAbi() {
        return POLICY_ABI;
    }

    public boolean allowCpuFallback() {
        return false;
    }

    public String compilationLocation() {
        return COMPILATION_LOCATION;
    }

    public boolean persistentCache() {
        return true;
    }

    private String canonicalJson() {
        return "{\n"
                + "  \"formatVersion\": " + FORMAT_VERSION + ",\n"
                + "  \"policyAbi\": \"" + json(POLICY_ABI) + "\",\n"
                + "  \"target\": \"" + json(target) + "\",\n"
                + "  \"targetSoc\": \"" + json(targetSoc) + "\",\n"
                + "  \"sourceSha256\": \"" + sourceSha256 + "\",\n"
                + "  \"allowCpuFallback\": false,\n"
                + "  \"compilationLocation\": \"" + COMPILATION_LOCATION + "\",\n"
                + "  \"persistentCache\": true\n"
                + "}\n";
    }

    private static void requireVulkanTarget(SdxTargetProfile target) throws IOException {
        if (target != SdxTargetProfile.ANDROID_ARM64_VULKAN) {
            throw invalid("Vulkan policy cannot describe target " + target);
        }
    }

    private static String requireSoc(String value) throws IOException {
        if (value == null || !SOC.matcher(value.trim()).matches()) {
            throw invalid(
                    "targetSoc must contain only ASCII letters, digits, dot, underscore, or dash");
        }
        return value.trim();
    }

    private static String requireSha256(String value, String label) throws IOException {
        if (value == null || !SHA256.matcher(value).matches()) {
            throw invalid(label + " must be a lowercase SHA-256 digest");
        }
        return value;
    }

    private static String requireString(Object value, String label) throws IOException {
        if (!(value instanceof String)) {
            throw invalid(label + " must be a string");
        }
        return (String) value;
    }

    private static void requireString(Object value, String label, String expected)
            throws IOException {
        String actual = requireString(value, label);
        if (!expected.equals(actual)) {
            throw invalid(label + " must be " + expected);
        }
    }

    private static void requireBoolean(
            Object value, String label, boolean expected) throws IOException {
        if (!(value instanceof Boolean) || ((Boolean) value) != expected) {
            throw invalid(label + " must be " + expected);
        }
    }

    private static void requireInteger(Object value, String label, int expected)
            throws IOException {
        if (!(value instanceof BigDecimal)
                || ((BigDecimal) value).compareTo(BigDecimal.valueOf(expected)) != 0) {
            throw invalid(label + " must be " + expected);
        }
    }

    private static String json(String value) {
        return value.replace("\\", "\\\\").replace("\"", "\\\"");
    }

    private static IOException invalid(String message) {
        return new IOException("Invalid SDX Vulkan device policy: " + message);
    }
}
