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

package org.nd4j.presets.cuda;

import org.bytedeco.javacpp.ClassProperties;
import org.bytedeco.javacpp.annotation.Properties;
import org.junit.jupiter.api.Test;
import org.nd4j.presets.SharedCompilerRuntime;

import java.net.URL;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Arrays;
import java.util.List;
import java.util.stream.Collectors;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertTrue;

class Nd4jCudaZludaClassifierTest {

    @Test
    void discoversVersionedZludaManifestExtension() throws Exception {
        Properties preset =
                Nd4jCudaPresets.class.getAnnotation(Properties.class);
        assertNotNull(preset, "CUDA preset must declare JavaCPP properties");

        List<String> extensions = Arrays.stream(preset.value())
                .flatMap(platform -> Arrays.stream(platform.extension()))
                .collect(Collectors.toList());
        assertTrue(extensions.contains("-zluda-rocm-7.2.4"));
        assertTrue(extensions.contains("-zluda-rocm-6.2.4"));
        assertTrue(extensions.contains("-zluda-rocm-10.0.0"));

        List<String> resources = Arrays.stream(preset.value())
                .flatMap(platform -> Arrays.stream(platform.resource()))
                .collect(Collectors.toList());
        assertTrue(resources.contains("rocblas/library"),
                "ZLUDA JavaCPP properties must extract legacy rocBLAS resources");
        assertTrue(resources.contains(".kpack"),
                "ZLUDA JavaCPP properties must extract ROCm Core SDK kernel packs");

        Path testClasses = Path.of(
                Nd4jCudaZludaClassifierTest.class.getProtectionDomain()
                        .getCodeSource().getLocation().toURI());
        Path pomPath = testClasses.resolve("../../pom.xml").normalize();
        String pom = Files.readString(pomPath);
        // Every platform/extension directory, not only the one being built: a stale tree from
        // an earlier classifier build in target/classes must never reach the unclassified JAR.
        assertTrue(pom.contains("<exclude>org/nd4j/linalg/jcublas/bindings/*/**/*</exclude>"),
                "Unclassified JAR must exclude every classifier tree");
        assertTrue(pom.contains("${javacpp.platform}${javacpp.platform.extension}/**</include>"),
                "Classifier JAR must include nested ROCm resources");

        ClassProperties properties = new ClassProperties();
        properties.addAll("platform.extension", extensions);

        String platform = "linux-x86_64";
        String selectedExtension = "-zluda-rocm-7.2.4";
        String selectedManifest = "org/nd4j/linalg/jcublas/bindings/"
                + platform + selectedExtension + "/"
                + SharedCompilerRuntime.MANIFEST_NAME;
        String rocm10Extension = "-zluda-rocm-10.0.0";
        String rocm10Manifest = "org/nd4j/linalg/jcublas/bindings/"
                + platform + rocm10Extension + "/"
                + SharedCompilerRuntime.MANIFEST_NAME;
        URL manifestUrl = new URL("file:/fixture/" + SharedCompilerRuntime.MANIFEST_NAME);
        ClassLoader resourceLoader = new ClassLoader(null) {
            @Override
            public URL getResource(String name) {
                return selectedManifest.equals(name) || rocm10Manifest.equals(name)
                        ? manifestUrl : null;
            }
        };

        assertEquals(
                selectedExtension,
                Nd4jCudaPresets.resolveBundledZludaExtension(
                        properties, platform, resourceLoader),
                "The 7.2.4 default must win when multiple classifiers are visible");
        ClassLoader rocm10OnlyLoader = new ClassLoader(null) {
            @Override
            public URL getResource(String name) {
                return rocm10Manifest.equals(name) ? manifestUrl : null;
            }
        };
        assertEquals(
                rocm10Extension,
                Nd4jCudaPresets.resolveBundledZludaExtension(
                        properties, platform, rocm10OnlyLoader));
        assertTrue(Nd4jCudaPresets.isZludaExtension(selectedExtension));
        assertTrue(Nd4jCudaPresets.isZludaExtension("-zluda"));
    }

    /**
     * JavaCPP hands the preset only the last matching @Platform's extensions; on any Linux
     * platform that is the ZLUDA-only "linux" entry. A -compile or -cudnn CUDA jar must still
     * be found (linux-arm64 cuda-13.1-compile failed with "No compiler runtime manifest").
     */
    @Test
    void findsBundledNonZludaClassifierWhenLinuxEntryListsOnlyZluda() {
        ClassProperties effective = new ClassProperties();
        effective.addAll("platform.extension",
                "-zluda-rocm-7.2.4", "-zluda-rocm-6.2.4", "-zluda-rocm-10.0.0");
        assertTrue(Nd4jCudaPresets.declaredExtensions("linux-arm64").contains("-compile"));
        assertTrue(Nd4jCudaPresets.declaredExtensions("linux-x86_64").contains("-cudnn"));

        for (String platform : new String[]{"linux-arm64", "linux-x86_64"}) {
            for (String extension : new String[]{"-compile", "-cudnn"}) {
                String manifest = "org/nd4j/linalg/jcublas/bindings/" + platform + extension
                        + "/" + SharedCompilerRuntime.MANIFEST_NAME;
                assertEquals(extension, Nd4jCudaPresets.resolveBundledExtension(
                        effective, platform, loaderWith(manifest)), platform + extension);
            }
            String baseOnly = "org/nd4j/linalg/jcublas/bindings/" + platform
                    + "/" + SharedCompilerRuntime.MANIFEST_NAME;
            assertEquals(null, Nd4jCudaPresets.resolveBundledExtension(
                    effective, platform, loaderWith(baseOnly)),
                    "the plain classifier needs no extension");
        }
        String zluda = "org/nd4j/linalg/jcublas/bindings/linux-x86_64-zluda-rocm-7.2.4/"
                + SharedCompilerRuntime.MANIFEST_NAME;
        String compile = "org/nd4j/linalg/jcublas/bindings/linux-x86_64-compile/"
                + SharedCompilerRuntime.MANIFEST_NAME;
        assertEquals("-zluda-rocm-7.2.4", Nd4jCudaPresets.resolveBundledExtension(
                effective, "linux-x86_64", loaderWith(zluda, compile)),
                "ZLUDA keeps precedence when both classifiers are visible");
    }

    private static ClassLoader loaderWith(String... resources) {
        List<String> names = Arrays.asList(resources);
        return new ClassLoader(null) {
            @Override
            public URL getResource(String name) {
                try {
                    return names.contains(name)
                            ? new URL("file:/fixture/" + SharedCompilerRuntime.MANIFEST_NAME) : null;
                } catch (java.net.MalformedURLException e) {
                    throw new IllegalStateException(e);
                }
            }
        };
    }
}
