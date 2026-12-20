/*
 *  ******************************************************************************
 *  *
 *  * This program and the accompanying materials are made available under the
 *  * terms of the Apache License, Version 2.0 which is available at
 *  * https://www.apache.org/licenses/LICENSE-2.0.
 *  *
 *  * SPDX-License-Identifier: Apache-2.0
 *  * *****************************************************************************
 */

package org.nd4j.nativeimage;

import org.nd4j.autodiff.functions.DifferentialFunction;
import org.nd4j.autodiff.samediff.optimize.Optimizer;
import org.nd4j.autodiff.samediff.optimize.OptimizerSet;

import java.io.File;
import java.net.URL;
import java.nio.file.Path;
import java.security.CodeSource;
import java.security.ProtectionDomain;
import java.util.Collections;
import java.util.Enumeration;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Set;
import java.util.function.Predicate;
import java.util.zip.ZipEntry;
import java.util.zip.ZipFile;

/**
 * Discovers the Java operation and graph-optimizer implementations shipped by {@code nd4j-api}.
 *
 * <p>ND4J constructs operation prototypes reflectively through
 * {@code DifferentialFunctionClassHolder} and graph optimizer passes through
 * {@code BaseOptimizerSet}. Keeping discovery next to the artifact avoids a
 * second, manually maintained list of classes for native-image builds.</p>
 */
public final class Nd4jOperationClassScanner {

    private static final List<String> OPS_PREFIXES = List.of(
            "org/nd4j/linalg/api/ops/",
            "org/eclipse/deeplearning4j/nd4j/linalg/api/ops/");

    private static final List<String> OPTIMIZER_PREFIXES = List.of(
            "org/nd4j/autodiff/samediff/optimize/optimizations/",
            "org/eclipse/deeplearning4j/nd4j/autodiff/samediff/optimize/optimizations/");

    private Nd4jOperationClassScanner() {
    }

    /**
     * Discover every ND4J operation class visible from the defining
     * {@link DifferentialFunction} artifact.
     *
     * @return an immutable set of operation classes
     */
    public static Set<Class<? extends DifferentialFunction>> discover() {
        return discover(defaultLoader());
    }

    static Set<Class<? extends DifferentialFunction>> discover(ClassLoader loader) {
        Set<String> classNames = collectClassNames(
                DifferentialFunction.class,
                Nd4jOperationClassScanner::isOperationClassEntry,
                "No ND4J operation classes found in ");

        Set<Class<? extends DifferentialFunction>> operations = new LinkedHashSet<>();
        for (String className : classNames) {
            try {
                Class<?> candidate = Class.forName(className, false, loader);
                if (DifferentialFunction.class.isAssignableFrom(candidate)) {
                    operations.add(candidate.asSubclass(DifferentialFunction.class));
                }
            } catch (ClassNotFoundException | LinkageError e) {
                throw new IllegalStateException(
                        "Unable to inspect ND4J operation class " + className, e);
            }
        }
        if (operations.isEmpty()) {
            throw new IllegalStateException(
                    "No DifferentialFunction implementations found in "
                            + codeSourceLocation(DifferentialFunction.class));
        }
        return Collections.unmodifiableSet(operations);
    }

    /**
     * Discover every SameDiff {@link OptimizerSet} and {@link Optimizer}
     * implementation shipped by {@code nd4j-api} so {@code BaseOptimizerSet}
     * reflective discovery works identically in GraalVM Native Image.
     *
     * @return an immutable set of optimizer set and optimizer classes
     */
    public static Set<Class<?>> discoverOptimizerClasses() {
        return discoverOptimizerClasses(defaultLoader());
    }

    static Set<Class<?>> discoverOptimizerClasses(ClassLoader loader) {
        Set<String> classNames = collectClassNames(
                OptimizerSet.class,
                Nd4jOperationClassScanner::isOptimizerClassEntry,
                "No SameDiff optimizer classes found in ");

        Set<Class<?>> optimizers = new LinkedHashSet<>();
        for (String className : classNames) {
            try {
                Class<?> candidate = Class.forName(className, false, loader);
                if (OptimizerSet.class.isAssignableFrom(candidate)
                        || Optimizer.class.isAssignableFrom(candidate)) {
                    optimizers.add(candidate);
                }
            } catch (ClassNotFoundException | LinkageError e) {
                throw new IllegalStateException(
                        "Unable to inspect SameDiff optimizer class " + className, e);
            }
        }
        if (optimizers.isEmpty()) {
            throw new IllegalStateException(
                    "No OptimizerSet/Optimizer implementations found in "
                            + codeSourceLocation(OptimizerSet.class));
        }
        return Collections.unmodifiableSet(optimizers);
    }

    private static ClassLoader defaultLoader() {
        ClassLoader loader = DifferentialFunction.class.getClassLoader();
        if (loader == null) {
            loader = Thread.currentThread().getContextClassLoader();
        }
        if (loader == null) {
            loader = ClassLoader.getSystemClassLoader();
        }
        return loader;
    }

    private static Set<String> collectClassNames(
            Class<?> anchor, Predicate<String> entryFilter, String emptyMessagePrefix) {
        Set<String> classNames = new LinkedHashSet<>();
        URL location = codeSourceLocation(anchor);
        if (location != null) {
            collectFromLocation(location, classNames, entryFilter);
        }
        if (classNames.isEmpty()) {
            collectFromClassPath(classNames, entryFilter);
        }
        if (classNames.isEmpty()) {
            throw new IllegalStateException(emptyMessagePrefix + location);
        }
        return classNames;
    }

    private static URL codeSourceLocation(Class<?> type) {
        try {
            ProtectionDomain domain = type.getProtectionDomain();
            CodeSource source = domain != null ? domain.getCodeSource() : null;
            return source != null ? source.getLocation() : null;
        } catch (SecurityException e) {
            return null;
        }
    }

    private static void collectFromLocation(
            URL location, Set<String> names, Predicate<String> entryFilter) {
        try {
            File file = new File(location.toURI());
            if (file.isFile()) {
                collectFromJar(file, names, entryFilter);
            } else if (file.isDirectory()) {
                collectFromDirectory(file.toPath(), file, names, entryFilter);
            }
        } catch (Exception e) {
            throw new IllegalStateException(
                    "Unable to scan ND4J classes from " + location, e);
        }
    }

    private static void collectFromClassPath(
            Set<String> names, Predicate<String> entryFilter) {
        String classPath = System.getProperty("java.class.path", "");
        for (String entry : classPath.split(File.pathSeparator)) {
            if (entry.isEmpty()) {
                continue;
            }
            File file = new File(entry);
            if (file.isFile() && entry.endsWith(".jar")) {
                collectFromJar(file, names, entryFilter);
            } else if (file.isDirectory()) {
                collectFromDirectory(file.toPath(), file, names, entryFilter);
            }
        }
    }

    private static void collectFromJar(
            File jar, Set<String> names, Predicate<String> entryFilter) {
        try (ZipFile zip = new ZipFile(jar)) {
            Enumeration<? extends ZipEntry> entries = zip.entries();
            while (entries.hasMoreElements()) {
                String entryName = entries.nextElement().getName();
                if (entryFilter.test(entryName)) {
                    names.add(entryToClassName(entryName));
                }
            }
        } catch (Exception e) {
            throw new IllegalStateException(
                    "Unable to scan ND4J classes from " + jar, e);
        }
    }

    private static void collectFromDirectory(
            Path root, File directory, Set<String> names, Predicate<String> entryFilter) {
        File[] children = directory.listFiles();
        if (children == null) {
            throw new IllegalStateException(
                    "Unable to list ND4J class directory " + directory);
        }
        for (File child : children) {
            if (child.isDirectory()) {
                collectFromDirectory(root, child, names, entryFilter);
            } else {
                String relative = root.relativize(child.toPath()).toString()
                        .replace(File.separatorChar, '/');
                if (entryFilter.test(relative)) {
                    names.add(entryToClassName(relative));
                }
            }
        }
    }

    static boolean isOperationClassEntry(String entryName) {
        return matchesAnyPrefix(entryName, OPS_PREFIXES)
                && entryName.endsWith(".class")
                && !entryName.endsWith("module-info.class")
                && !entryName.endsWith("package-info.class");
    }

    static boolean isOptimizerClassEntry(String entryName) {
        return matchesAnyPrefix(entryName, OPTIMIZER_PREFIXES)
                && entryName.endsWith(".class")
                && !entryName.endsWith("module-info.class")
                && !entryName.endsWith("package-info.class");
    }

    private static boolean matchesAnyPrefix(String entryName, List<String> prefixes) {
        for (String prefix : prefixes) {
            if (entryName.startsWith(prefix)) {
                return true;
            }
        }
        return false;
    }

    static String entryToClassName(String entryName) {
        return entryName.substring(0, entryName.length() - ".class".length())
                .replace('/', '.');
    }
}
