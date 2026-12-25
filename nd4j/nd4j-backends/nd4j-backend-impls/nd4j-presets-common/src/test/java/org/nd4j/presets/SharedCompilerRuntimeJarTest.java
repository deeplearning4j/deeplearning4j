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
import org.junit.jupiter.api.Assumptions;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import java.io.File;
import java.io.IOException;
import java.lang.reflect.Proxy;
import java.net.URL;
import java.net.URLClassLoader;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.security.MessageDigest;
import java.util.Properties;
import java.util.jar.JarEntry;
import java.util.jar.JarOutputStream;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

class SharedCompilerRuntimeJarTest {

    private static final String RESOURCE_ROOT =
            "org/nd4j/presets/runtime-jar-fixture/";

    @TempDir
    static Path temporaryDirectory;

    @Test
    void materializesAliasesBesideCanonicalRuntimeFromJarResources()
            throws Exception {
        Assumptions.assumeTrue(
                System.getProperty("os.name", "").toLowerCase().contains("linux"));
        Assumptions.assumeTrue(
                System.getProperty("os.arch", "").matches("amd64|x86_64"));

        String classifierRoot = RESOURCE_ROOT + "linux-x86_64/";
        Path fixtureJar = temporaryDirectory.resolve("runtime-fixture.jar");
        try (JarOutputStream output = new JarOutputStream(
                Files.newOutputStream(fixtureJar))) {
            addEntry(output, classifierRoot + SharedCompilerRuntime.MANIFEST_NAME,
                    String.join("\n",
                            "# nd4j-shared-runtime-manifest-v1",
                            "# runtime-count=1",
                            "# runtime-alias-count=2",
                            "# resource-count=2",
                            "# resource=rocblas/library/TensileLibrary.dat",
                            "# resource=.kpack/blas_lib_gfx1103.kpack",
                            "# runtime-alias=libcuda.so->libnvcuda.so",
                            "# runtime-alias=libcuda.so.1->libnvcuda.so",
                            "libnvcuda.so",
                            ""));
            addEntry(output, classifierRoot + "libnvcuda.so", "canonical-runtime");
            addEntry(output, classifierRoot + "libcuda.so", "packaged-alias");
            addEntry(output, classifierRoot + "libcuda.so.1", "packaged-alias");
            addEntry(output, classifierRoot
                    + "rocblas/library/TensileLibrary.dat", "tensile-data");
            addEntry(output, classifierRoot
                    + ".kpack/blas_lib_gfx1103.kpack", "blas-kpack");
        }

        String cacheProperty = "org.bytedeco.javacpp.cachedir";
        String previousCache = System.getProperty(cacheProperty);
        Path cacheDirectory = temporaryDirectory.resolve("javacpp-cache");
        System.setProperty(cacheProperty, cacheDirectory.toString());
        try (URLClassLoader resourceLoader = new URLClassLoader(
                new URL[]{fixtureJar.toUri().toURL()}, null)) {
            Class<?> presetClass = Proxy.newProxyInstance(
                    resourceLoader,
                    new Class<?>[]{Runnable.class},
                    (proxy, method, arguments) -> null).getClass();
            Properties loaderProperties = Loader.loadProperties();
            assertEquals("linux-x86_64", loaderProperties.getProperty("platform"));

            ClassProperties properties = new ClassProperties(loaderProperties);
            assertEquals(1, SharedCompilerRuntime.configure(
                    properties, presetClass, RESOURCE_ROOT));

            URL canonicalResource = resourceLoader.getResource(
                    classifierRoot + "libnvcuda.so");
            assertTrue(canonicalResource != null);
            File cachedCanonical = Loader.cacheResource(canonicalResource);
            assertTrue(cachedCanonical != null && cachedCanonical.isFile());
            Path canonicalPath = cachedCanonical.toPath();
            assertTrue(Files.isSameFile(
                    canonicalPath.resolveSibling("libcuda.so"), canonicalPath));
            assertTrue(Files.isSameFile(
                    canonicalPath.resolveSibling("libcuda.so.1"), canonicalPath));
            Path materializedTensile = canonicalPath.getParent().resolve(
                    "rocblas/library/TensileLibrary.dat");
            assertTrue(Files.isRegularFile(materializedTensile));
            assertEquals("tensile-data", Files.readString(materializedTensile));
            URL tensileResource = resourceLoader.getResource(
                    classifierRoot + "rocblas/library/TensileLibrary.dat");
            assertTrue(tensileResource != null);
            File cachedTensile = Loader.cacheResource(tensileResource);
            assertTrue(cachedTensile != null && cachedTensile.isFile());
            assertEquals(
                    "blas-kpack",
                    Files.readString(canonicalPath.getParent().resolve(
                            ".kpack/blas_lib_gfx1103.kpack")));
        } finally {
            if (previousCache == null) {
                System.clearProperty(cacheProperty);
            } else {
                System.setProperty(cacheProperty, previousCache);
            }
        }
    }

    @Test
    void honorsResolvedExtensionWhenMultipleClassifierManifestsExist()
            throws Exception {
        Assumptions.assumeTrue(
                System.getProperty("os.name", "").toLowerCase().contains("linux"));
        Assumptions.assumeTrue(
                System.getProperty("os.arch", "").matches("amd64|x86_64"));

        String defaultExtension = "-zluda-rocm-7.2.4";
        String rocm10Extension = "-zluda-rocm-10.0.0";
        String defaultRoot = RESOURCE_ROOT + "linux-x86_64" + defaultExtension + "/";
        String rocm10Root = RESOURCE_ROOT + "linux-x86_64" + rocm10Extension + "/";
        Path fixtureJar = temporaryDirectory.resolve("multi-classifier-fixture.jar");
        try (JarOutputStream output = new JarOutputStream(
                Files.newOutputStream(fixtureJar))) {
            addEntry(output, defaultRoot + SharedCompilerRuntime.MANIFEST_NAME,
                    "# nd4j-shared-runtime-manifest-v1\n"
                            + "# runtime-count=1\nlibdefault.so\n");
            addEntry(output, defaultRoot + "libdefault.so", "default");
            addEntry(output, rocm10Root + SharedCompilerRuntime.MANIFEST_NAME,
                    "# nd4j-shared-runtime-manifest-v1\n"
                            + "# runtime-count=1\nlibrocm10.so\n");
            addEntry(output, rocm10Root + "librocm10.so", "rocm10");
        }

        String cacheProperty = "org.bytedeco.javacpp.cachedir";
        String previousCache = System.getProperty(cacheProperty);
        System.setProperty(
                cacheProperty,
                temporaryDirectory.resolve("multi-classifier-cache").toString());
        try (URLClassLoader resourceLoader = new URLClassLoader(
                new URL[]{fixtureJar.toUri().toURL()}, null)) {
            Class<?> presetClass = Proxy.newProxyInstance(
                    resourceLoader,
                    new Class<?>[]{Runnable.class},
                    (proxy, method, arguments) -> null).getClass();
            Properties loaderProperties = Loader.loadProperties();
            Assumptions.assumeTrue(loaderProperties.getProperty(
                    "platform.extension", "").isEmpty());
            ClassProperties properties = new ClassProperties(loaderProperties);
            properties.get("platform.extension").clear();
            properties.get("platform.extension").add(defaultExtension);
            properties.get("platform.extension").add(rocm10Extension);

            assertEquals(1, SharedCompilerRuntime.configure(
                    properties,
                    presetClass,
                    RESOURCE_ROOT,
                    defaultExtension));
            assertTrue(properties.get("platform.preload").stream()
                    .anyMatch(value -> value.contains("libdefault.so")));
            assertTrue(properties.get("platform.preload").stream()
                    .noneMatch(value -> value.contains("librocm10.so")));
        } finally {
            if (previousCache == null) {
                System.clearProperty(cacheProperty);
            } else {
                System.setProperty(cacheProperty, previousCache);
            }
        }
    }

    @Test
    void materializesMlxMetallibBesideCanonicalRuntimeFromJarResources()
            throws Exception {
        Properties loaderProperties = Loader.loadProperties();
        String platform = loaderProperties.getProperty("platform");
        Assumptions.assumeTrue(platform != null && !platform.isEmpty());

        String classifierRoot = RESOURCE_ROOT + platform + "/";
        Path fixtureJar = temporaryDirectory.resolve("mlx-metallib-fixture.jar");
        try (JarOutputStream output = new JarOutputStream(
                Files.newOutputStream(fixtureJar))) {
            addEntry(output, classifierRoot + SharedCompilerRuntime.MANIFEST_NAME,
                    String.join("\n",
                            "# nd4j-shared-runtime-manifest-v1",
                            "# runtime-count=1",
                            "# resource-count=1",
                            "# resource=mlx.metallib",
                            "libmlx.dylib",
                            ""));
            addEntry(output, classifierRoot + "libmlx.dylib", "mlx-runtime");
            addEntry(output, classifierRoot + "mlx.metallib", "compiled-metal-shaders");
        }

        String cacheProperty = "org.bytedeco.javacpp.cachedir";
        String previousCache = System.getProperty(cacheProperty);
        Path cacheDirectory = temporaryDirectory.resolve("mlx-javacpp-cache");
        System.setProperty(cacheProperty, cacheDirectory.toString());
        try (URLClassLoader resourceLoader = new URLClassLoader(
                new URL[]{fixtureJar.toUri().toURL()}, null)) {
            Class<?> presetClass = Proxy.newProxyInstance(
                    resourceLoader,
                    new Class<?>[]{Runnable.class},
                    (proxy, method, arguments) -> null).getClass();

            ClassProperties properties = new ClassProperties(loaderProperties);
            assertEquals(1, SharedCompilerRuntime.configure(
                    properties, presetClass, RESOURCE_ROOT));

            URL canonicalResource = resourceLoader.getResource(
                    classifierRoot + "libmlx.dylib");
            assertTrue(canonicalResource != null);
            File cachedCanonical = Loader.cacheResource(canonicalResource);
            assertTrue(cachedCanonical != null && cachedCanonical.isFile());
            Path materializedMetallib = cachedCanonical.toPath().getParent()
                    .resolve("mlx.metallib");
            assertTrue(Files.isRegularFile(materializedMetallib));
            assertEquals("compiled-metal-shaders",
                    Files.readString(materializedMetallib));
        } finally {
            if (previousCache == null) {
                System.clearProperty(cacheProperty);
            } else {
                System.setProperty(cacheProperty, previousCache);
            }
        }
    }

    @Test
    void materializesSplitPlatformDepsJarsIntoPrimaryCacheDirectory()
            throws Exception {
        Assumptions.assumeTrue(
                System.getProperty("os.name", "").toLowerCase().contains("linux"));
        Assumptions.assumeTrue(
                System.getProperty("os.arch", "").matches("amd64|x86_64"));

        String classifierRoot = RESOURCE_ROOT + "linux-x86_64/";
        Path primaryJar = temporaryDirectory.resolve("split-primary.jar");
        try (JarOutputStream output = new JarOutputStream(
                Files.newOutputStream(primaryJar))) {
            addEntry(output, classifierRoot + SharedCompilerRuntime.MANIFEST_NAME,
                    String.join("\n",
                            "# nd4j-shared-runtime-manifest-v1",
                            "# runtime-count=3",
                            "# runtime-alias-count=2",
                            "# resource-count=2",
                            "# resource=rocblas/library/TensileLibrary.dat",
                            "# resource=.kpack/blas_lib_gfx1103.kpack",
                            "# runtime-alias=libcuda.so->libnvcuda.so",
                            "# runtime-alias=libcuda.so.1->libnvcuda.so",
                            "libnvcuda.so",
                            "libLLVM.so.23.0git",
                            "libMLIR.so.23.0git",
                            ""));
            addEntry(output, classifierRoot + "libnd4jcuda.so", "primary-backend");
        }

        Path deps1Jar = temporaryDirectory.resolve("split-deps1.jar");
        try (JarOutputStream output = new JarOutputStream(
                Files.newOutputStream(deps1Jar))) {
            addEntry(output, classifierRoot + "libnvcuda.so", "canonical-zluda");
            addEntry(output, classifierRoot + "libcuda.so", "packaged-alias");
            addEntry(output, classifierRoot + "libcuda.so.1", "packaged-alias");
            addEntry(output, classifierRoot + "libLLVM.so.23.0git", "llvm-runtime");
        }

        Path deps2Jar = temporaryDirectory.resolve("split-deps2.jar");
        try (JarOutputStream output = new JarOutputStream(
                Files.newOutputStream(deps2Jar))) {
            addEntry(output, classifierRoot + "libMLIR.so.23.0git", "mlir-runtime");
            addEntry(output, classifierRoot + "rocblas/library/TensileLibrary.dat",
                    "split-tensile-data");
            addEntry(output, classifierRoot + ".kpack/blas_lib_gfx1103.kpack",
                    "split-blas-kpack");
        }

        String cacheProperty = "org.bytedeco.javacpp.cachedir";
        String previousCache = System.getProperty(cacheProperty);
        Path cacheDirectory = temporaryDirectory.resolve("javacpp-split-cache");
        System.setProperty(cacheProperty, cacheDirectory.toString());
        try (URLClassLoader resourceLoader = new URLClassLoader(
                new URL[]{
                        primaryJar.toUri().toURL(),
                        deps1Jar.toUri().toURL(),
                        deps2Jar.toUri().toURL()
                }, null)) {
            Class<?> presetClass = Proxy.newProxyInstance(
                    resourceLoader,
                    new Class<?>[]{Runnable.class},
                    (proxy, method, arguments) -> null).getClass();
            Properties loaderProperties = Loader.loadProperties();
            ClassProperties properties = new ClassProperties(loaderProperties);

            assertEquals(3, SharedCompilerRuntime.configure(
                    properties, presetClass, RESOURCE_ROOT));

            URL backendResource = resourceLoader.getResource(
                    classifierRoot + "libnd4jcuda.so");
            assertTrue(backendResource != null);
            Path primaryDir = Loader.cacheResource(backendResource)
                    .toPath().toAbsolutePath().normalize().getParent();

            assertEquals(primaryDir.toString(),
                    properties.get("platform.preloadpath").get(0));
            assertEquals("canonical-zluda",
                    Files.readString(primaryDir.resolve("libnvcuda.so")));
            assertEquals("llvm-runtime",
                    Files.readString(primaryDir.resolve("libLLVM.so.23.0git")));
            assertEquals("mlir-runtime",
                    Files.readString(primaryDir.resolve("libMLIR.so.23.0git")));
            assertTrue(Files.isSameFile(
                    primaryDir.resolve("libcuda.so"),
                    primaryDir.resolve("libnvcuda.so")));
            assertTrue(Files.isSameFile(
                    primaryDir.resolve("libcuda.so.1"),
                    primaryDir.resolve("libnvcuda.so")));
            assertEquals("split-tensile-data",
                    Files.readString(primaryDir.resolve("rocblas/library/TensileLibrary.dat")));
            assertEquals("split-blas-kpack",
                    Files.readString(primaryDir.resolve(".kpack/blas_lib_gfx1103.kpack")));
        } finally {
            if (previousCache == null) {
                System.clearProperty(cacheProperty);
            } else {
                System.setProperty(cacheProperty, previousCache);
            }
        }
    }

    @Test
    void reassemblesChunkedPrimaryBinaryFromSplitDepsJarsAndHitsCache()
            throws Exception {
        Assumptions.assumeTrue(
                System.getProperty("os.name", "").toLowerCase().contains("linux"));
        Assumptions.assumeTrue(
                System.getProperty("os.arch", "").matches("amd64|x86_64"));

        String classifierRoot = RESOURCE_ROOT + "linux-x86_64/";
        byte[] part0 = "chunk-zero-binary-payload-".getBytes(StandardCharsets.UTF_8);
        byte[] part1 = "chunk-one-binary-payload".getBytes(StandardCharsets.UTF_8);
        byte[] fullPayload = new byte[part0.length + part1.length];
        System.arraycopy(part0, 0, fullPayload, 0, part0.length);
        System.arraycopy(part1, 0, fullPayload, part0.length, part1.length);

        MessageDigest sha = MessageDigest.getInstance("SHA-256");
        byte[] digest = sha.digest(fullPayload);
        StringBuilder hex = new StringBuilder(digest.length * 2);
        for (byte b : digest) {
            hex.append(Character.forDigit((b >>> 4) & 0xF, 16));
            hex.append(Character.forDigit(b & 0xF, 16));
        }

        Path primaryJar = temporaryDirectory.resolve("chunked-primary.jar");
        try (JarOutputStream output = new JarOutputStream(
                Files.newOutputStream(primaryJar))) {
            addEntry(output, classifierRoot + SharedCompilerRuntime.MANIFEST_NAME,
                    "# nd4j-shared-runtime-manifest-v1\n# runtime-count=0\n");
            addEntry(output, classifierRoot + SharedCompilerRuntime.SPLIT_BINARY_MANIFEST_NAME,
                    String.join("\n",
                            "# nd4j-split-binary-manifest-v1",
                            "# binary-count=1",
                            "libnd4jcuda.so|sha256=" + hex + "|size=" + fullPayload.length
                                    + "|chunks=libnd4jcuda.so.part0,libnd4jcuda.so.part1",
                            ""));
            addEntry(output, classifierRoot + "libjnind4jcuda.so", "jni-bridge");
        }

        Path deps1Jar = temporaryDirectory.resolve("chunked-deps1.jar");
        try (JarOutputStream output = new JarOutputStream(
                Files.newOutputStream(deps1Jar))) {
            addBytesEntry(output, classifierRoot + "libnd4jcuda.so.part0", part0);
        }

        Path deps2Jar = temporaryDirectory.resolve("chunked-deps2.jar");
        try (JarOutputStream output = new JarOutputStream(
                Files.newOutputStream(deps2Jar))) {
            addBytesEntry(output, classifierRoot + "libnd4jcuda.so.part1", part1);
        }

        String cacheProperty = "org.bytedeco.javacpp.cachedir";
        String previousCache = System.getProperty(cacheProperty);
        Path cacheDirectory = temporaryDirectory.resolve("javacpp-chunked-cache");
        System.setProperty(cacheProperty, cacheDirectory.toString());
        try {
            try (URLClassLoader resourceLoader = new URLClassLoader(
                    new URL[]{
                            primaryJar.toUri().toURL(),
                            deps1Jar.toUri().toURL(),
                            deps2Jar.toUri().toURL()
                    }, null)) {
                Class<?> presetClass = Proxy.newProxyInstance(
                        resourceLoader,
                        new Class<?>[]{Runnable.class},
                        (proxy, method, arguments) -> null).getClass();
                ClassProperties properties = new ClassProperties(Loader.loadProperties());

                assertEquals(0, SharedCompilerRuntime.configure(
                        properties, presetClass, RESOURCE_ROOT));

                URL jniResource = resourceLoader.getResource(
                        classifierRoot + "libjnind4jcuda.so");
                assertTrue(jniResource != null);
                Path primaryDir = Loader.cacheResource(jniResource)
                        .toPath().toAbsolutePath().normalize().getParent();

                assertEquals(primaryDir.toString(),
                        properties.get("platform.preloadpath").get(0));
                assertEquals(primaryDir.toString(),
                        properties.get("platform.linkpath").get(0));
                Path reassembled = primaryDir.resolve("libnd4jcuda.so");
                assertTrue(Files.isRegularFile(reassembled));
                assertArrayEquals(fullPayload, Files.readAllBytes(reassembled));

                // Second configure call hits cached reassembled binary cleanly.
                ClassProperties secondProperties = new ClassProperties(Loader.loadProperties());
                assertEquals(0, SharedCompilerRuntime.configure(
                        secondProperties, presetClass, RESOURCE_ROOT));
                assertArrayEquals(fullPayload, Files.readAllBytes(reassembled));
            }

            // Missing -deps2 JAR fails closed with clear diagnostic when cache is clean.
            Path missingPrimaryJar = temporaryDirectory.resolve("chunked-missing-primary.jar");
            Files.copy(primaryJar, missingPrimaryJar);
            try (URLClassLoader incompleteLoader = new URLClassLoader(
                    new URL[]{
                            missingPrimaryJar.toUri().toURL(),
                            deps1Jar.toUri().toURL()
                    }, null)) {
                Class<?> presetClass = Proxy.newProxyInstance(
                        incompleteLoader,
                        new Class<?>[]{Runnable.class},
                        (proxy, method, arguments) -> null).getClass();
                ClassProperties properties = new ClassProperties(Loader.loadProperties());
                IllegalStateException failure = assertThrows(
                        IllegalStateException.class,
                        () -> SharedCompilerRuntime.configure(
                                properties, presetClass, RESOURCE_ROOT));
                assertTrue(failure.getMessage().contains("libnd4jcuda.so.part1"));
            }
        } finally {
            if (previousCache == null) {
                System.clearProperty(cacheProperty);
            } else {
                System.setProperty(cacheProperty, previousCache);
            }
        }
    }

    private static void addEntry(
            JarOutputStream output, String name, String contents) throws IOException {
        addBytesEntry(output, name, contents.getBytes(StandardCharsets.UTF_8));
    }

    private static void addBytesEntry(
            JarOutputStream output, String name, byte[] contents) throws IOException {
        output.putNextEntry(new JarEntry(name));
        output.write(contents);
        output.closeEntry();
    }
}
