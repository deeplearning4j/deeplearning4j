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

package org.nd4j.presets.cpu;

import org.bytedeco.javacpp.ClassProperties;
import org.bytedeco.javacpp.Loader;
import org.bytedeco.javacpp.annotation.Platform;
import org.junit.jupiter.api.Test;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Properties;

import static org.junit.jupiter.api.Assertions.assertDoesNotThrow;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

class Nd4jCpuPresetsTest {

    @Test
    void skipsSharedCompilerRuntimeManifestOnIosAndAndroid() {
        Nd4jCpuPresets presets = new Nd4jCpuPresets();
        for (String platform : List.of("ios-arm64", "android-arm64")) {
            Properties base = new Properties();
            base.setProperty("platform", platform);
            ClassProperties classProperties = new ClassProperties(base);
            assertDoesNotThrow(() -> presets.init(classProperties), platform);
        }
    }

    @Test
    void linksGccRuntimeOnlyForLinuxArm64() {
        List<String> arm64Links = platformLinks("linux-arm64");
        assertTrue(arm64Links.contains("nd4jcpu"));
        assertTrue(arm64Links.contains("dl"));
        assertTrue(arm64Links.contains("gcc"));

        for (String platform : List.of("linux-x86_64", "android-arm64", "macosx-arm64")) {
            assertFalse(platformLinks(platform).contains("gcc"), platform);
        }
    }

    @Test
    void acceptsLinuxArm64UnifiedCompileExtensions() {
        List<String> declaredExtensions = new ArrayList<>();
        for (Platform configuration : presetPlatforms()) {
            declaredExtensions.addAll(Arrays.asList(configuration.extension()));
        }
        for (String extension : List.of("-onednn-compile", "-armcompute-compile")) {
            assertTrue(declaredExtensions.contains(extension), extension);
            List<String> links = platformLinks("linux-arm64", extension);
            assertTrue(links.contains("nd4jcpu"), extension);
            assertTrue(links.contains("dl"), extension);
            assertTrue(links.contains("gcc"), extension);
        }
    }

    private static Platform[] presetPlatforms() {
        return Nd4jCpuPresets.class
                .getAnnotation(org.bytedeco.javacpp.annotation.Properties.class)
                .value();
    }

    private static List<String> platformLinks(String platform) {
        return platformLinks(platform, "");
    }

    private static List<String> platformLinks(String platform, String extension) {
        Properties platformProperties = new Properties();
        platformProperties.putAll(Loader.loadProperties());
        platformProperties.setProperty("platform", platform);
        platformProperties.setProperty("platform.extension", extension);

        List<String> links = new ArrayList<>();
        for (Platform configuration : presetPlatforms()) {
            if (Loader.checkPlatform(configuration, platformProperties)) {
                links.addAll(Arrays.asList(configuration.link()));
            }
        }
        return links;
    }
}
